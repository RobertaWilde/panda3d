"""Scoped, authoritative map-marker replication.

This module provides the server-side data model used for player map markers.
The important security property is that a client never supplies its own
identity or the owner of a marker.  :class:`MapMarkerServer` binds a connection
to a :class:`MarkerIdentity` and always uses that server-side binding when
reading or writing.  Identity and scope fields in wire messages are ignored.

Marker writes are append-oriented.  New markers receive server-generated IDs,
and updates/deletes use an expected revision (compare-and-swap).  Concurrent
writers therefore either create independent markers or one writer succeeds
while stale writers receive :class:`MarkerConflictError`; a write is never
silently replaced by the last packet to arrive.

Visibility has three independent namespaces:

* ``team`` markers are readable by players on the same team.  A spectator
  must be explicitly granted the team in ``observed_team_ids``.
* ``player`` markers are private to one player.
* ``spectator`` markers are private to one spectator.

The module intentionally depends only on the Python standard library so the
authorization and concurrency behaviour can be tested without a built Panda3D
installation.  It can be used directly by an AI repository or wrapped by a
different transport.
"""

from __future__ import annotations

import copy
import math
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Dict, FrozenSet, Hashable, Iterable, Optional, Tuple


__all__ = [
    "MarkerVisibility",
    "MarkerRole",
    "MarkerScope",
    "MarkerIdentity",
    "MapMarker",
    "MapMarkerStore",
    "MapMarkerServer",
    "MapMarkerClient",
    "MarkerError",
    "MarkerAccessError",
    "MarkerConflictError",
    "MarkerNotFoundError",
    "MarkerValidationError",
]


class MarkerError(Exception):
    """Base class for marker errors safe to translate into a wire response."""

    code = "marker-error"

    def __init__(self, message: str, *, code: Optional[str] = None) -> None:
        super().__init__(message)
        if code is not None:
            self.code = code


class MarkerAccessError(MarkerError):
    """The authenticated identity may not read or write the requested scope."""

    code = "access-denied"


class MarkerConflictError(MarkerError):
    """The marker changed after the caller's expected revision."""

    code = "conflict"

    def __init__(self, marker_id: str, expected_revision: int,
                 current_revision: int) -> None:
        super().__init__(
            "marker %s is at revision %s, not %s" %
            (marker_id, current_revision, expected_revision))
        self.marker_id = marker_id
        self.expected_revision = expected_revision
        self.current_revision = current_revision


class MarkerNotFoundError(MarkerError):
    """The marker does not exist, or is not visible to this identity."""

    code = "not-found"


class MarkerValidationError(MarkerError, ValueError):
    """A marker field is malformed."""

    code = "invalid"


class MarkerVisibility(str, Enum):
    """The three non-overlapping marker namespaces."""

    TEAM = "team"
    PLAYER = "player"
    SPECTATOR = "spectator"

    def __str__(self) -> str:
        return self.value


class MarkerRole(str, Enum):
    """The authenticated role of a marker client."""

    PLAYER = "player"
    SPECTATOR = "spectator"

    def __str__(self) -> str:
        return self.value


def _require_id(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value:
        raise MarkerValidationError("%s must be a non-empty string" % field)
    return value


@dataclass(frozen=True)
class MarkerScope:
    """A namespace and the team/player/spectator that owns it."""

    visibility: MarkerVisibility
    owner_id: str

    def __post_init__(self) -> None:
        try:
            visibility = MarkerVisibility(self.visibility)
        except (TypeError, ValueError):
            raise MarkerValidationError(
                "visibility must be one of team, player, or spectator")
        object.__setattr__(self, "visibility", visibility)
        object.__setattr__(self, "owner_id", _require_id(self.owner_id, "owner_id"))

    @classmethod
    def team(cls, team_id: str) -> "MarkerScope":
        return cls(MarkerVisibility.TEAM, team_id)

    @classmethod
    def player(cls, player_id: str) -> "MarkerScope":
        return cls(MarkerVisibility.PLAYER, player_id)

    @classmethod
    def spectator(cls, spectator_id: str) -> "MarkerScope":
        return cls(MarkerVisibility.SPECTATOR, spectator_id)

    def to_payload(self) -> Dict[str, str]:
        return {
            "visibility": self.visibility.value,
            "owner_id": self.owner_id,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "MarkerScope":
        if not isinstance(payload, Mapping):
            raise MarkerValidationError("scope must be a mapping")
        try:
            return cls(payload["visibility"], payload["owner_id"])
        except KeyError as error:
            raise MarkerValidationError("scope is missing %s" % error.args[0])


@dataclass(frozen=True)
class MarkerIdentity:
    """An identity established by the server's login/authentication layer.

    A network client must never be allowed to construct or choose this object
    directly.  The transport binds it to a connection, and the store uses that
    binding for every authorization decision.
    """

    player_id: Optional[str] = None
    team_id: Optional[str] = None
    spectator_id: Optional[str] = None
    observed_team_ids: FrozenSet[str] = frozenset()

    def __post_init__(self) -> None:
        if self.player_id is not None:
            object.__setattr__(
                self, "player_id", _require_id(self.player_id, "player_id"))
        if self.team_id is not None:
            object.__setattr__(
                self, "team_id", _require_id(self.team_id, "team_id"))
        if self.spectator_id is not None:
            object.__setattr__(
                self, "spectator_id", _require_id(self.spectator_id, "spectator_id"))

        if self.player_id is None and self.spectator_id is None:
            raise MarkerValidationError(
                "identity requires a player_id or a spectator_id")
        if self.player_id is not None and self.spectator_id is not None:
            raise MarkerValidationError(
                "player_id and spectator_id are mutually exclusive")

        observed = frozenset(
            _require_id(team_id, "observed_team_ids entry")
            for team_id in self.observed_team_ids)
        object.__setattr__(self, "observed_team_ids", observed)

    @classmethod
    def player(cls, player_id: str, team_id: Optional[str] = None) -> "MarkerIdentity":
        return cls(player_id=player_id, team_id=team_id)

    @classmethod
    def spectator(cls, spectator_id: str,
                  observed_team_ids: Iterable[str] = ()) -> "MarkerIdentity":
        return cls(spectator_id=spectator_id,
                   observed_team_ids=frozenset(observed_team_ids))

    @property
    def role(self) -> MarkerRole:
        if self.player_id is not None:
            return MarkerRole.PLAYER
        return MarkerRole.SPECTATOR

    @property
    def actor_id(self) -> str:
        return self.player_id if self.player_id is not None else self.spectator_id

    def can_read(self, scope: MarkerScope) -> bool:
        if scope.visibility == MarkerVisibility.TEAM:
            if self.player_id is not None:
                return self.team_id == scope.owner_id
            return scope.owner_id in self.observed_team_ids
        if scope.visibility == MarkerVisibility.PLAYER:
            return self.player_id is not None and self.player_id == scope.owner_id
        return (self.spectator_id is not None and
                self.spectator_id == scope.owner_id)

    def can_write(self, visibility: MarkerVisibility) -> bool:
        if visibility == MarkerVisibility.TEAM:
            return self.player_id is not None and self.team_id is not None
        if visibility == MarkerVisibility.PLAYER:
            return self.player_id is not None
        return self.spectator_id is not None

    def scope_for_write(self, visibility: MarkerVisibility) -> MarkerScope:
        try:
            visibility = MarkerVisibility(visibility)
        except (TypeError, ValueError):
            raise MarkerValidationError(
                "visibility must be one of team, player, or spectator")

        if visibility == MarkerVisibility.TEAM:
            if self.player_id is None or self.team_id is None:
                raise MarkerAccessError(
                    "only a player with a team may write team markers")
            return MarkerScope.team(self.team_id)
        if visibility == MarkerVisibility.PLAYER:
            if self.player_id is None:
                raise MarkerAccessError(
                    "only a player may write player markers")
            return MarkerScope.player(self.player_id)
        if self.spectator_id is None:
            raise MarkerAccessError(
                "only a spectator may write spectator markers")
        return MarkerScope.spectator(self.spectator_id)


_UNSET = object()


def _freeze_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        frozen = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise MarkerValidationError("marker data keys must be strings")
            frozen[key] = _freeze_value(item)
        return MappingProxyType(frozen)
    if isinstance(value, list):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, tuple):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return frozenset(_freeze_value(item) for item in value)
    if isinstance(value, (str, bytes, int, float, bool, type(None))):
        return value
    return copy.deepcopy(value)


def _thaw_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_value(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_value(item) for item in value]
    if isinstance(value, frozenset):
        return [_thaw_value(item) for item in value]
    return copy.deepcopy(value)


def _normalize_position(position: Any) -> Tuple[float, ...]:
    if isinstance(position, (str, bytes, Mapping)):
        raise MarkerValidationError("position must be a sequence of numbers")
    try:
        values = tuple(position)
    except TypeError:
        raise MarkerValidationError("position must be a sequence of numbers")
    if not 2 <= len(values) <= 4:
        raise MarkerValidationError("position must contain two to four coordinates")

    normalized = []
    for value in values:
        if isinstance(value, bool):
            raise MarkerValidationError("position coordinates must be numbers")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError):
            raise MarkerValidationError("position coordinates must be numbers")
        if not math.isfinite(number):
            raise MarkerValidationError("position coordinates must be finite")
        normalized.append(number)
    return tuple(normalized)


def _validate_revision(revision: Any, field: str = "expected_revision") -> int:
    if isinstance(revision, bool) or not isinstance(revision, int):
        raise MarkerValidationError("%s must be a non-negative integer" % field)
    if revision < 0:
        raise MarkerValidationError("%s must be a non-negative integer" % field)
    return revision


@dataclass(frozen=True)
class MapMarker:
    """An immutable marker snapshot.

    ``sequence`` is a server-wide commit order.  Replicas use it to discard
    out-of-order snapshots and events.  ``revision`` is per-marker and is used
    by writers for compare-and-swap.
    """

    marker_id: str
    scope: MarkerScope
    position: Tuple[float, ...]
    label: str
    data: Mapping[str, Any]
    revision: int
    sequence: int
    created_by: str
    updated_by: str
    created_at: float
    updated_at: float
    deleted: bool = False

    def to_payload(self) -> Dict[str, Any]:
        return {
            "marker_id": self.marker_id,
            "scope": self.scope.to_payload(),
            "position": list(self.position),
            "label": self.label,
            "data": _thaw_value(self.data),
            "revision": self.revision,
            "sequence": self.sequence,
            "created_by": self.created_by,
            "updated_by": self.updated_by,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "deleted": self.deleted,
        }

    @classmethod
    def from_payload(cls, payload: Mapping[str, Any]) -> "MapMarker":
        if not isinstance(payload, Mapping):
            raise MarkerValidationError("marker must be a mapping")
        try:
            return cls(
                marker_id=_require_id(payload["marker_id"], "marker_id"),
                scope=MarkerScope.from_payload(payload["scope"]),
                position=_normalize_position(payload["position"]),
                label=str(payload.get("label", "")),
                data=_freeze_value(payload.get("data") or {}),
                revision=_validate_revision(payload["revision"], "revision"),
                sequence=_validate_revision(payload["sequence"], "sequence"),
                created_by=_require_id(payload["created_by"], "created_by"),
                updated_by=_require_id(
                    payload.get("updated_by", payload["created_by"]),
                    "updated_by"),
                created_at=float(payload["created_at"]),
                updated_at=float(payload["updated_at"]),
                deleted=bool(payload.get("deleted", False)),
            )
        except KeyError as error:
            raise MarkerValidationError("marker is missing %s" % error.args[0])


class MapMarkerStore:
    """Thread-safe authoritative store for scoped map markers."""

    def __init__(self, clock: Optional[Callable[[], float]] = None) -> None:
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._markers: Dict[str, MapMarker] = {}
        self._sequence = 0

    @property
    def sequence(self) -> int:
        with self._lock:
            return self._sequence

    def _next_sequence(self) -> int:
        self._sequence += 1
        return self._sequence

    def _new_marker_id(self) -> str:
        while True:
            marker_id = uuid.uuid4().hex
            if marker_id not in self._markers:
                return marker_id

    def can_read(self, identity: MarkerIdentity, marker: MapMarker) -> bool:
        return identity.can_read(marker.scope)

    def create_marker(self, identity: MarkerIdentity,
                      visibility: MarkerVisibility,
                      position: Any,
                      label: str = "",
                      data: Optional[Mapping[str, Any]] = None) -> MapMarker:
        """Create a marker owned by the authenticated identity's scope."""

        if not isinstance(identity, MarkerIdentity):
            raise MarkerValidationError("identity is required")
        scope = identity.scope_for_write(visibility)
        position = _normalize_position(position)
        if not isinstance(label, str):
            raise MarkerValidationError("label must be a string")
        if data is None:
            data = {}
        if not isinstance(data, Mapping):
            raise MarkerValidationError("data must be a mapping")

        with self._lock:
            now = float(self._clock())
            sequence = self._next_sequence()
            marker = MapMarker(
                marker_id=self._new_marker_id(),
                scope=scope,
                position=position,
                label=label,
                data=_freeze_value(data),
                revision=1,
                sequence=sequence,
                created_by=identity.actor_id,
                updated_by=identity.actor_id,
                created_at=now,
                updated_at=now,
            )
            self._markers[marker.marker_id] = marker
            return marker

    def get_marker(self, identity: MarkerIdentity, marker_id: str) -> MapMarker:
        """Return an active marker visible to ``identity``.

        Invisible and non-existent markers deliberately raise the same error,
        preventing a client from probing for marker IDs outside its scope.
        """

        marker_id = _require_id(marker_id, "marker_id")
        with self._lock:
            marker = self._markers.get(marker_id)
            if marker is None or marker.deleted:
                raise MarkerNotFoundError("marker %s does not exist" % marker_id)
            if not self.can_read(identity, marker):
                raise MarkerNotFoundError("marker %s does not exist" % marker_id)
            return marker

    def list_markers(self, identity: MarkerIdentity,
                     visibility: Optional[MarkerVisibility] = None,
                     after_sequence: int = 0) -> Tuple[MapMarker, ...]:
        """List active markers visible to ``identity`` in commit order.

        An optional visibility filter is useful for map layers, but it only
        narrows the result after authorization.  It can never widen it.
        """

        after_sequence = _validate_revision(after_sequence, "after_sequence")
        if visibility is not None:
            try:
                visibility = MarkerVisibility(visibility)
            except (TypeError, ValueError):
                raise MarkerValidationError(
                    "visibility must be one of team, player, or spectator")

        with self._lock:
            markers = [
                marker for marker in self._markers.values()
                if not marker.deleted and
                marker.sequence > after_sequence and
                (visibility is None or marker.scope.visibility == visibility) and
                self.can_read(identity, marker)
            ]
        markers.sort(key=lambda marker: marker.sequence)
        return tuple(markers)

    def snapshot_markers(self, identity: MarkerIdentity,
                         visibility: Optional[MarkerVisibility] = None,
                         after_sequence: int = 0) -> Tuple[Tuple[MapMarker, ...], int]:
        """Return markers and a sequence number from one atomic snapshot."""

        with self._lock:
            markers = self.list_markers(
                identity, visibility=visibility, after_sequence=after_sequence)
            return markers, self._sequence

    def update_marker(self, identity: MarkerIdentity, marker_id: str,
                      expected_revision: int,
                      position: Any = _UNSET,
                      label: Any = _UNSET,
                      data: Any = _UNSET) -> MapMarker:
        """Atomically update a visible marker if its revision is unchanged."""

        marker_id = _require_id(marker_id, "marker_id")
        expected_revision = _validate_revision(expected_revision)
        if position is _UNSET and label is _UNSET and data is _UNSET:
            raise MarkerValidationError("no marker fields were supplied")

        if position is not _UNSET:
            position = _normalize_position(position)
        if label is not _UNSET and not isinstance(label, str):
            raise MarkerValidationError("label must be a string")
        if data is not _UNSET:
            if not isinstance(data, Mapping):
                raise MarkerValidationError("data must be a mapping")
            data = _freeze_value(data)

        with self._lock:
            current = self._markers.get(marker_id)
            if current is None or not self.can_read(identity, current):
                raise MarkerNotFoundError("marker %s does not exist" % marker_id)
            if not identity.can_write(current.scope.visibility):
                raise MarkerAccessError("identity may not update this marker")
            if current.revision != expected_revision:
                raise MarkerConflictError(
                    marker_id, expected_revision, current.revision)
            if current.deleted:
                raise MarkerNotFoundError("marker %s does not exist" % marker_id)

            updated = MapMarker(
                marker_id=current.marker_id,
                scope=current.scope,
                position=current.position if position is _UNSET else position,
                label=current.label if label is _UNSET else label,
                data=current.data if data is _UNSET else data,
                revision=current.revision + 1,
                sequence=self._next_sequence(),
                created_by=current.created_by,
                updated_by=identity.actor_id,
                created_at=current.created_at,
                updated_at=float(self._clock()),
            )
            self._markers[marker_id] = updated
            return updated

    def delete_marker(self, identity: MarkerIdentity, marker_id: str,
                      expected_revision: int) -> MapMarker:
        """Atomically tombstone a visible marker if its revision is unchanged."""

        marker_id = _require_id(marker_id, "marker_id")
        expected_revision = _validate_revision(expected_revision)

        with self._lock:
            current = self._markers.get(marker_id)
            if current is None or not self.can_read(identity, current):
                raise MarkerNotFoundError("marker %s does not exist" % marker_id)
            if not identity.can_write(current.scope.visibility):
                raise MarkerAccessError("identity may not delete this marker")
            if current.revision != expected_revision:
                raise MarkerConflictError(
                    marker_id, expected_revision, current.revision)
            if current.deleted:
                raise MarkerNotFoundError("marker %s does not exist" % marker_id)

            deleted = MapMarker(
                marker_id=current.marker_id,
                scope=current.scope,
                position=current.position,
                label=current.label,
                data=current.data,
                revision=current.revision + 1,
                sequence=self._next_sequence(),
                created_by=current.created_by,
                updated_by=identity.actor_id,
                created_at=current.created_at,
                updated_at=float(self._clock()),
                deleted=True,
            )
            self._markers[marker_id] = deleted
            return deleted


def _request_id(message: Mapping[str, Any]) -> Any:
    request_id = message.get("request_id")
    if isinstance(request_id, (str, int)) and not isinstance(request_id, bool):
        return request_id
    return None


class MapMarkerServer:
    """Replication boundary for :class:`MapMarkerStore`.

    Connections are registered with a server-authenticated identity.  All
    session/player/team/spectator values in incoming messages are ignored.
    """

    def __init__(self, store: Optional[MapMarkerStore] = None,
                 send: Optional[Callable[[Hashable, Dict[str, Any]], None]] = None) -> None:
        self._store = store or MapMarkerStore()
        self._default_send = send
        self._lock = threading.RLock()
        self._commit_lock = threading.RLock()
        self._send_lock = threading.RLock()
        self._connections: Dict[Hashable, Tuple[MarkerIdentity, Optional[Callable[[Dict[str, Any]], None]]]] = {}

    @property
    def store(self) -> MapMarkerStore:
        return self._store

    def bind_connection(self, connection_id: Hashable, identity: MarkerIdentity,
                        send: Optional[Callable[[Dict[str, Any]], None]] = None) -> Dict[str, Any]:
        """Bind a connection to an authenticated identity.

        Returns an initial snapshot filtered for that identity.  A connection
        may not silently replace an existing identity binding.
        """

        if not isinstance(identity, MarkerIdentity):
            raise MarkerValidationError("identity is required")
        with self._lock:
            if connection_id in self._connections:
                raise MarkerValidationError(
                    "connection %r is already bound" % (connection_id,))
            self._connections[connection_id] = (identity, send)

        snapshot = self._snapshot(identity)
        self._send(connection_id, snapshot)
        return snapshot

    def unbind_connection(self, connection_id: Hashable) -> None:
        with self._lock:
            self._connections.pop(connection_id, None)

    def identity_for_connection(self, connection_id: Hashable) -> MarkerIdentity:
        with self._lock:
            binding = self._connections.get(connection_id)
        if binding is None:
            raise MarkerAccessError("connection is not authenticated")
        return binding[0]

    def handle_message(self, connection_id: Hashable,
                       message: Mapping[str, Any]) -> Dict[str, Any]:
        """Process one client request and return its response.

        Pushed marker events are delivered through the connection's send
        callback.  A forged ``identity``, ``player_id``, ``team_id`` or
        ``scope`` in ``message`` has no effect.
        """

        if not isinstance(message, Mapping):
            return self._error(
                MarkerValidationError("request must be a mapping"), None)

        request_id = _request_id(message)
        try:
            identity = self.identity_for_connection(connection_id)
        except MarkerAccessError as error:
            return self._error(error, request_id)

        action = message.get("type")
        try:
            if action == "list":
                return self._handle_list(identity, message, request_id)
            if action == "get":
                return self._handle_get(identity, message, request_id)
            if action == "create":
                return self._handle_create(connection_id, identity, message, request_id)
            if action == "update":
                return self._handle_update(connection_id, identity, message, request_id)
            if action == "delete":
                return self._handle_delete(connection_id, identity, message, request_id)
            raise MarkerValidationError("unknown marker request type %r" % (action,))
        except MarkerConflictError as error:
            response = self._error(error, request_id)
            response["current_revision"] = error.current_revision
            return response
        except MarkerNotFoundError as error:
            return self._error(error, request_id)
        except MarkerError as error:
            return self._error(error, request_id)
        except (TypeError, ValueError) as error:
            return self._error(MarkerValidationError(str(error)), request_id)

    def _handle_list(self, identity: MarkerIdentity, message: Mapping[str, Any],
                     request_id: Any) -> Dict[str, Any]:
        visibility = message.get("visibility")
        after_sequence = message.get("after_sequence", 0)
        markers, sequence = self._store.snapshot_markers(
            identity, visibility=visibility, after_sequence=after_sequence)
        return self._snapshot(identity, markers=markers, sequence=sequence,
                              request_id=request_id,
                              complete=after_sequence == 0 and visibility is None)

    def _handle_get(self, identity: MarkerIdentity, message: Mapping[str, Any],
                    request_id: Any) -> Dict[str, Any]:
        marker = self._store.get_marker(identity, message.get("marker_id"))
        return {
            "type": "marker",
            "ok": True,
            "request_id": request_id,
            "action": "upsert",
            "marker": marker.to_payload(),
        }

    def _handle_create(self, connection_id: Hashable, identity: MarkerIdentity,
                       message: Mapping[str, Any], request_id: Any) -> Dict[str, Any]:
        with self._commit_lock:
            marker = self._store.create_marker(
                identity,
                message.get("visibility"),
                message.get("position"),
                label=message.get("label", ""),
                data=message.get("data"),
            )
            self._broadcast(marker, "upsert")
        return {
            "type": "marker",
            "ok": True,
            "request_id": request_id,
            "action": "upsert",
            "marker": marker.to_payload(),
        }

    def _handle_update(self, connection_id: Hashable, identity: MarkerIdentity,
                       message: Mapping[str, Any], request_id: Any) -> Dict[str, Any]:
        updates = {}
        for field in ("position", "label", "data"):
            if field in message:
                updates[field] = message[field]
        with self._commit_lock:
            marker = self._store.update_marker(
                identity,
                message.get("marker_id"),
                message.get("expected_revision"),
                **updates)
            self._broadcast(marker, "upsert")
        return {
            "type": "marker",
            "ok": True,
            "request_id": request_id,
            "action": "upsert",
            "marker": marker.to_payload(),
        }

    def _handle_delete(self, connection_id: Hashable, identity: MarkerIdentity,
                       message: Mapping[str, Any], request_id: Any) -> Dict[str, Any]:
        with self._commit_lock:
            marker = self._store.delete_marker(
                identity,
                message.get("marker_id"),
                message.get("expected_revision"))
            self._broadcast(marker, "delete")
        return {
            "type": "marker",
            "ok": True,
            "request_id": request_id,
            "action": "delete",
            "marker": marker.to_payload(),
        }

    def _snapshot(self, identity: MarkerIdentity,
                  markers: Optional[Iterable[MapMarker]] = None,
                  sequence: Optional[int] = None,
                  request_id: Any = None,
                  complete: bool = True) -> Dict[str, Any]:
        if markers is None or sequence is None:
            markers, sequence = self._store.snapshot_markers(identity)
        marker_list = list(markers)
        return {
            "type": "snapshot",
            "ok": True,
            "request_id": request_id,
            "sequence": sequence,
            "complete": complete,
            "markers": [marker.to_payload() for marker in marker_list],
        }

    def _broadcast(self, marker: MapMarker, action: str) -> None:
        with self._lock:
            connections = list(self._connections.items())

        event = {
            "type": "marker",
            "ok": True,
            "request_id": None,
            "action": action,
            "marker": marker.to_payload(),
        }
        for connection_id, (identity, _) in connections:
            if self._store.can_read(identity, marker):
                self._send(connection_id, event)

    def _send(self, connection_id: Hashable, message: Dict[str, Any]) -> None:
        with self._lock:
            binding = self._connections.get(connection_id)
        if binding is None:
            return
        send = binding[1] or self._default_send
        if send is None:
            return
        with self._send_lock:
            try:
                if binding[1] is not None:
                    send(copy.deepcopy(message))
                else:
                    send(connection_id, copy.deepcopy(message))
            except Exception:
                # A broken connection must not roll back an accepted write.
                pass

    @staticmethod
    def _error(error: MarkerError, request_id: Any) -> Dict[str, Any]:
        return {
            "type": "error",
            "ok": False,
            "request_id": request_id,
            "code": error.code,
            "message": str(error),
        }


class MapMarkerClient:
    """Client-side mirror fed only by server-authorized snapshots and events."""

    def __init__(self, send: Callable[[Dict[str, Any]], None]) -> None:
        self._send = send
        self._lock = threading.RLock()
        self._markers: Dict[str, MapMarker] = {}
        self._last_sequence = 0
        self._next_request_id = 1
        self.last_error: Optional[Dict[str, Any]] = None

    @property
    def last_sequence(self) -> int:
        with self._lock:
            return self._last_sequence

    def markers(self) -> Tuple[MapMarker, ...]:
        with self._lock:
            markers = list(self._markers.values())
        markers.sort(key=lambda marker: marker.sequence)
        return tuple(markers)

    def get_marker(self, marker_id: str) -> Optional[MapMarker]:
        with self._lock:
            return self._markers.get(marker_id)

    def request_snapshot(self, visibility: Optional[MarkerVisibility] = None,
                         after_sequence: int = 0) -> Any:
        message = {
            "type": "list",
            "after_sequence": after_sequence,
        }
        if visibility is not None:
            message["visibility"] = MarkerVisibility(visibility).value
        return self._request(message)

    def request_marker(self, marker_id: str) -> Any:
        return self._request({"type": "get", "marker_id": marker_id})

    def create_marker(self, visibility: MarkerVisibility, position: Any,
                      label: str = "", data: Optional[Mapping[str, Any]] = None) -> Any:
        message = {
            "type": "create",
            "visibility": MarkerVisibility(visibility).value,
            "position": list(position),
            "label": label,
            "data": copy.deepcopy(dict(data or {})),
        }
        return self._request(message)

    def update_marker(self, marker_id: str, expected_revision: int,
                      position: Any = _UNSET, label: Any = _UNSET,
                      data: Any = _UNSET) -> Any:
        message = {
            "type": "update",
            "marker_id": marker_id,
            "expected_revision": expected_revision,
        }
        if position is not _UNSET:
            message["position"] = list(position)
        if label is not _UNSET:
            message["label"] = label
        if data is not _UNSET:
            message["data"] = copy.deepcopy(dict(data))
        return self._request(message)

    def delete_marker(self, marker_id: str, expected_revision: int) -> Any:
        return self._request({
            "type": "delete",
            "marker_id": marker_id,
            "expected_revision": expected_revision,
        })

    def handle_message(self, message: Mapping[str, Any]) -> None:
        if not isinstance(message, Mapping):
            self.last_error = {
                "type": "error",
                "code": "invalid",
                "message": "server message must be a mapping",
            }
            return

        msg_type = message.get("type")
        if msg_type == "error":
            self.last_error = dict(message)
            return
        if msg_type == "snapshot":
            self._apply_snapshot(message)
            return
        if msg_type == "marker":
            self._apply_event(message)
            return
        self.last_error = {
            "type": "error",
            "code": "invalid",
            "message": "unknown server message type %r" % (msg_type,),
        }

    def _request(self, message: Dict[str, Any]) -> int:
        with self._lock:
            request_id = self._next_request_id
            self._next_request_id += 1
        message["request_id"] = request_id
        self._send(message)
        return request_id

    def _apply_snapshot(self, message: Mapping[str, Any]) -> None:
        try:
            sequence = _validate_revision(message.get("sequence", 0), "sequence")
            incoming = [
                MapMarker.from_payload(payload)
                for payload in message.get("markers", ())
            ]
        except (MarkerError, TypeError, ValueError) as error:
            self.last_error = {
                "type": "error",
                "code": "invalid",
                "message": str(error),
            }
            return

        with self._lock:
            if sequence < self._last_sequence:
                return
            incoming_ids = {marker.marker_id for marker in incoming}
            for marker in incoming:
                current = self._markers.get(marker.marker_id)
                if current is None or marker.sequence >= current.sequence:
                    if marker.deleted:
                        self._markers.pop(marker.marker_id, None)
                    else:
                        self._markers[marker.marker_id] = marker
                self._last_sequence = max(self._last_sequence, marker.sequence)

            if message.get("complete"):
                # A full snapshot is also the authoritative deletion record.
                # Keep only local entries that arrived after the snapshot.
                for marker_id, current in list(self._markers.items()):
                    if (marker_id not in incoming_ids and
                            current.sequence <= sequence):
                        del self._markers[marker_id]

            self._last_sequence = max(self._last_sequence, sequence)
            self.last_error = None

    def _apply_event(self, message: Mapping[str, Any]) -> None:
        try:
            marker = MapMarker.from_payload(message["marker"])
        except (KeyError, MarkerError, TypeError, ValueError) as error:
            self.last_error = {
                "type": "error",
                "code": "invalid",
                "message": str(error),
            }
            return

        with self._lock:
            if marker.sequence <= self._last_sequence:
                return
            current = self._markers.get(marker.marker_id)
            if current is not None and current.sequence >= marker.sequence:
                return
            if marker.deleted:
                self._markers.pop(marker.marker_id, None)
            else:
                self._markers[marker.marker_id] = marker
            self._last_sequence = max(self._last_sequence, marker.sequence)
            self.last_error = None
