#!/usr/bin/env python3
"""Acceptance tests for scoped map-marker replication.

These tests intentionally import the source tree directly so they can run
without a built Panda3D installation:

    python3 tests/distributed/test_map_marker.py -v
"""

import sys
import threading
import unittest
from pathlib import Path


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
SOURCE_ROOT = REPOSITORY_ROOT / "direct" / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from distributed.MapMarker import (  # noqa: E402
    MapMarkerClient,
    MapMarkerServer,
    MapMarkerStore,
    MarkerAccessError,
    MarkerConflictError,
    MarkerIdentity,
    MarkerNotFoundError,
    MarkerVisibility,
)


class LoopbackServer:
    """Bind a server and record everything pushed to each connection."""

    def __init__(self):
        self.store = MapMarkerStore()
        self.server = MapMarkerServer(self.store)
        self.inboxes = {}

    def bind(self, connection_id, identity):
        inbox = []
        self.inboxes[connection_id] = inbox
        snapshot = self.server.bind_connection(
            connection_id, identity, send=inbox.append)
        return snapshot, inbox

    def request(self, connection_id, message):
        return self.server.handle_message(connection_id, message)


class ScopeIsolationTests(unittest.TestCase):

    def setUp(self):
        self.store = MapMarkerStore()
        self.blue_player = MarkerIdentity.player("blue-1", "blue")
        self.blue_teammate = MarkerIdentity.player("blue-2", "blue")
        self.red_player = MarkerIdentity.player("red-1", "red")
        self.spectator = MarkerIdentity.spectator("observer-1")
        self.observed_spectator = MarkerIdentity.spectator(
            "observer-2", ["blue"])

    def test_team_markers_do_not_cross_team_boundaries(self):
        marker = self.store.create_marker(
            self.blue_player, MarkerVisibility.TEAM, (1, 2), "attack")

        self.assertEqual(
            [item.marker_id for item in self.store.list_markers(self.blue_player)],
            [marker.marker_id])
        self.assertEqual(
            [item.marker_id for item in self.store.list_markers(self.blue_teammate)],
            [marker.marker_id])
        self.assertEqual(self.store.list_markers(self.red_player), ())
        self.assertEqual(self.store.list_markers(self.spectator), ())

    def test_player_and_spectator_markers_remain_private(self):
        player_marker = self.store.create_marker(
            self.blue_player, MarkerVisibility.PLAYER, (3, 4), "private")
        spectator_marker = self.store.create_marker(
            self.spectator, MarkerVisibility.SPECTATOR, (5, 6), "overlay")

        self.assertEqual(self.store.list_markers(self.blue_teammate), ())
        self.assertEqual(self.store.list_markers(self.red_player), ())
        self.assertEqual(self.store.list_markers(self.spectator), (spectator_marker,))
        self.assertEqual(
            [marker.marker_id for marker in self.store.list_markers(self.blue_player)],
            [player_marker.marker_id])
        with self.assertRaises(MarkerNotFoundError):
            self.store.get_marker(self.blue_teammate, player_marker.marker_id)
        with self.assertRaises(MarkerNotFoundError):
            self.store.get_marker(self.blue_player, spectator_marker.marker_id)

    def test_spectator_access_requires_explicit_team_grant(self):
        marker = self.store.create_marker(
            self.blue_player, MarkerVisibility.TEAM, (7, 8))

        self.assertEqual(
            [item.marker_id for item in
             self.store.list_markers(self.observed_spectator)],
            [marker.marker_id])
        with self.assertRaises(MarkerAccessError):
            self.store.create_marker(
                self.observed_spectator, MarkerVisibility.TEAM, (7, 8))

    def test_marker_scope_cannot_be_changed_by_an_update(self):
        marker = self.store.create_marker(
            self.blue_player, MarkerVisibility.PLAYER, (0, 0))
        updated = self.store.update_marker(
            self.blue_player, marker.marker_id, marker.revision,
            position=(10, 10))

        self.assertEqual(updated.scope, marker.scope)


class WireAuthorizationTests(unittest.TestCase):

    def setUp(self):
        self.loopback = LoopbackServer()
        self.blue = self.loopback.bind(
            1, MarkerIdentity.player("blue-1", "blue"))[0]
        self.red = self.loopback.bind(
            2, MarkerIdentity.player("red-1", "red"))[0]
        self.spectator = self.loopback.bind(
            3, MarkerIdentity.spectator("observer-1"))[0]

    def test_create_ignores_client_supplied_owner_and_scope(self):
        response = self.loopback.request(1, {
            "type": "create",
            "visibility": "team",
            "position": [1, 2],
            "label": "blue marker",
            "team_id": "red",
            "player_id": "red-1",
            "owner_id": "red",
            "scope": {"visibility": "team", "owner_id": "red"},
        })

        self.assertTrue(response["ok"])
        self.assertEqual(response["marker"]["scope"],
                         {"visibility": "team", "owner_id": "blue"})
        self.assertEqual(response["marker"]["created_by"], "blue-1")

    def test_forged_identity_cannot_read_another_team(self):
        marker = self.loopback.request(1, {
            "type": "create",
            "visibility": "team",
            "position": [1, 2],
        })["marker"]

        red_list = self.loopback.request(2, {
            "type": "list",
            "identity": {"player_id": "blue-1", "team_id": "blue"},
            "player_id": "blue-1",
            "team_id": "blue",
            "scope": {"visibility": "team", "owner_id": "blue"},
        })
        red_get = self.loopback.request(2, {
            "type": "get",
            "marker_id": marker["marker_id"],
            "identity": {"player_id": "blue-1", "team_id": "blue"},
        })

        self.assertEqual(red_list["markers"], [])
        self.assertFalse(red_get["ok"])
        self.assertEqual(red_get["code"], "not-found")
        self.assertEqual(
            [message["type"] for message in self.loopback.inboxes[2]],
            ["snapshot"])

    def test_forged_identity_cannot_update_or_delete_another_team(self):
        marker = self.loopback.request(1, {
            "type": "create",
            "visibility": "team",
            "position": [1, 2],
        })["marker"]

        update = self.loopback.request(2, {
            "type": "update",
            "marker_id": marker["marker_id"],
            "expected_revision": marker["revision"],
            "label": "stolen",
            "team_id": "blue",
        })
        delete = self.loopback.request(2, {
            "type": "delete",
            "marker_id": marker["marker_id"],
            "expected_revision": marker["revision"],
            "team_id": "blue",
        })

        self.assertFalse(update["ok"])
        self.assertFalse(delete["ok"])
        self.assertEqual(update["code"], "not-found")
        self.assertEqual(delete["code"], "not-found")
        still_there = self.loopback.request(1, {
            "type": "get",
            "marker_id": marker["marker_id"],
        })
        self.assertEqual(still_there["marker"]["revision"], 1)
        self.assertEqual(still_there["marker"]["label"], "")

    def test_teammates_receive_events_but_other_roles_do_not(self):
        teammate = self.loopback.bind(
            4, MarkerIdentity.player("blue-2", "blue"))
        marker = self.loopback.request(1, {
            "type": "create",
            "visibility": "team",
            "position": [3, 4],
            "label": "shared",
        })["marker"]

        self.assertEqual(
            [message["marker"]["marker_id"]
             for message in teammate[1] if message["type"] == "marker"],
            [marker["marker_id"]])
        self.assertEqual(
            [message["type"] for message in self.loopback.inboxes[2]],
            ["snapshot"])
        self.assertEqual(
            [message["type"] for message in self.loopback.inboxes[3]],
            ["snapshot"])

    def test_unbound_connection_is_rejected(self):
        response = self.loopback.request(99, {"type": "list"})

        self.assertFalse(response["ok"])
        self.assertEqual(response["code"], "access-denied")

    def test_spectator_private_marker_is_not_sent_to_players(self):
        marker = self.loopback.request(3, {
            "type": "create",
            "visibility": "spectator",
            "position": [5, 6],
        })["marker"]

        self.assertTrue(marker["marker_id"])
        self.assertEqual(
            [message["type"] for message in self.loopback.inboxes[1]],
            ["snapshot"])
        self.assertEqual(
            [message["type"] for message in self.loopback.inboxes[2]],
            ["snapshot"])
        spectator_list = self.loopback.request(3, {"type": "list"})
        self.assertEqual(
            [item["marker_id"] for item in spectator_list["markers"]],
            [marker["marker_id"]])
        self.assertFalse(self.loopback.request(3, {
            "type": "create",
            "visibility": "team",
            "position": [5, 6],
        })["ok"])


class ConcurrencyTests(unittest.TestCase):

    def test_parallel_creates_are_all_retained_with_unique_ids(self):
        store = MapMarkerStore()
        identity = MarkerIdentity.player("player-1", "blue")
        created = []
        created_lock = threading.Lock()
        start = threading.Barrier(16)

        def worker(worker_id):
            start.wait()
            local = []
            for index in range(40):
                local.append(store.create_marker(
                    identity,
                    MarkerVisibility.TEAM,
                    (worker_id, index),
                    "%s-%s" % (worker_id, index)))
            with created_lock:
                created.extend(local)

        threads = [
            threading.Thread(target=worker, args=(worker_id,))
            for worker_id in range(16)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(len(created), 640)
        self.assertEqual(len({marker.marker_id for marker in created}), 640)
        self.assertEqual(len(store.list_markers(identity)), 640)
        self.assertEqual(store.sequence, 640)

    def test_compare_and_swap_prevents_concurrent_overwrite(self):
        store = MapMarkerStore()
        identity = MarkerIdentity.player("player-1", "blue")
        marker = store.create_marker(
            identity, MarkerVisibility.TEAM, (0, 0), "start")
        results = []
        results_lock = threading.Lock()
        start = threading.Barrier(16)

        def worker(worker_id):
            start.wait()
            try:
                updated = store.update_marker(
                    identity, marker.marker_id, marker.revision,
                    label="writer-%s" % worker_id)
            except MarkerConflictError as error:
                with results_lock:
                    results.append(("conflict", error.current_revision))
            else:
                with results_lock:
                    results.append(("updated", updated.revision))

        threads = [
            threading.Thread(target=worker, args=(worker_id,))
            for worker_id in range(16)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(
            sum(1 for kind, revision in results if kind == "updated"), 1)
        self.assertEqual(
            sum(1 for kind, revision in results if kind == "conflict"), 15)
        self.assertTrue(all(
            revision == 2 for kind, revision in results
            if kind == "conflict"))
        final = store.get_marker(identity, marker.marker_id)
        self.assertEqual(final.revision, 2)
        self.assertTrue(final.label.startswith("writer-"))

    def test_server_serializes_concurrent_events_in_commit_order(self):
        identity = MarkerIdentity.player("player-1", "blue")
        server = MapMarkerServer()
        events = []
        server.bind_connection(1, identity, send=events.append)
        start = threading.Barrier(12)
        errors = []
        errors_lock = threading.Lock()

        def worker(worker_id):
            start.wait()
            for index in range(20):
                try:
                    server.handle_message(1, {
                        "type": "create",
                        "visibility": "team",
                        "position": [worker_id, index],
                    })
                except Exception as error:
                    with errors_lock:
                        errors.append(error)

        threads = [
            threading.Thread(target=worker, args=(worker_id,))
            for worker_id in range(12)
        ]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()

        self.assertEqual(errors, [])
        pushed = [
            event["marker"] for event in events
            if event["type"] == "marker"
        ]
        self.assertEqual(len(pushed), 240)
        self.assertEqual(
            [marker["sequence"] for marker in pushed],
            list(range(1, 241)))
        self.assertEqual(len({marker["marker_id"] for marker in pushed}), 240)

    def test_delete_uses_the_same_revision_guard(self):
        store = MapMarkerStore()
        identity = MarkerIdentity.player("player-1", "blue")
        marker = store.create_marker(
            identity, MarkerVisibility.TEAM, (0, 0))

        deleted = store.delete_marker(
            identity, marker.marker_id, marker.revision)
        self.assertTrue(deleted.deleted)
        self.assertEqual(deleted.revision, marker.revision + 1)
        with self.assertRaises(MarkerConflictError):
            store.delete_marker(
                identity, marker.marker_id, marker.revision)
        with self.assertRaises(MarkerNotFoundError):
            store.get_marker(identity, marker.marker_id)


class ClientReplicaTests(unittest.TestCase):

    def test_client_applies_snapshot_events_and_ignores_stale_packets(self):
        store = MapMarkerStore()
        identity = MarkerIdentity.player("player-1", "blue")
        server = MapMarkerServer(store)
        inbox = []
        client = MapMarkerClient(inbox.append)

        server.bind_connection(1, identity, send=client.handle_message)
        client.request_snapshot()
        self.assertEqual(inbox[-1]["type"], "list")

        first = store.create_marker(
            identity, MarkerVisibility.TEAM, (0, 0), "one")
        second = store.update_marker(
            identity, first.marker_id, first.revision, label="two")
        client.handle_message({
            "type": "marker",
            "action": "upsert",
            "marker": second.to_payload(),
        })
        self.assertEqual(client.get_marker(first.marker_id).label, "two")

        client.handle_message({
            "type": "marker",
            "action": "upsert",
            "marker": first.to_payload(),
        })
        self.assertEqual(client.get_marker(first.marker_id).label, "two")

        deleted = store.delete_marker(
            identity, second.marker_id, second.revision)
        client.handle_message({
            "type": "marker",
            "action": "delete",
            "marker": deleted.to_payload(),
        })
        self.assertIsNone(client.get_marker(first.marker_id))

        client.handle_message({
            "type": "marker",
            "action": "upsert",
            "marker": dict(second.to_payload(), label="stale"),
        })
        self.assertIsNone(client.get_marker(first.marker_id))

    def test_complete_snapshot_removes_markers_deleted_while_offline(self):
        client = MapMarkerClient(lambda message: None)
        identity = MarkerIdentity.player("player-1", "blue")
        store = MapMarkerStore()
        marker = store.create_marker(
            identity, MarkerVisibility.TEAM, (0, 0))

        client.handle_message({
            "type": "snapshot",
            "sequence": marker.sequence,
            "complete": True,
            "markers": [marker.to_payload()],
        })
        self.assertIsNotNone(client.get_marker(marker.marker_id))

        store.delete_marker(identity, marker.marker_id, marker.revision)
        client.handle_message({
            "type": "snapshot",
            "sequence": store.sequence,
            "complete": True,
            "markers": [],
        })
        self.assertIsNone(client.get_marker(marker.marker_id))


if __name__ == "__main__":
    unittest.main()
