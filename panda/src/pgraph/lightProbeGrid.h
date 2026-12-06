/**
 * Light probe grid with tetrahedral barycentric interpolation.
 *
 * The grid owns a set of named light probes at 3D positions and a mesh of
 * tetrahedra whose corners reference probes.  Every frame,
 * LightProbeGrid::update_queries() walks the moving objects' positions and
 * fills a ProbeQueryTable: one ProbeQueryRecord per object containing the
 * object position, the owning tetrahedron id, and the four
 * probe/weight pairs.  Weights are barycentric coordinates, clamped and
 * renormalized so that interpolation stays continuous across tetrahedron
 * faces and degrades gracefully (out-of-bounds fallback) when a point leaves
 * the mesh.  Deleted probes invalidate every tetrahedron that references
 * them, and all resolution events feed ProbeJumpStats.
 */

#ifndef LIGHTPROBEGRID_H
#define LIGHTPROBEGRID_H

#include "pandabase.h"

#include "referenceCount.h"
#include "pointerTo.h"
#include "luse.h"
#include "pta_LVecBase3.h"
#include "pta_int.h"
#include "pvector.h"
#include "pmap.h"

#include <string>

class ProbeQueryRecord;

/**
 * Flat, cache-friendly tetrahedron geometry used by the per-frame hot path.
 * The three precomputed normals are (e2 x e3), (e3 x e1) and (e1 x e2) where
 * e1 = B-A, e2 = C-A, e3 = D-A; barycentric weights then reduce to three
 * dot products plus lambda_A = 1 - lambda_B - lambda_C - lambda_D.
 */
struct LightProbeTetraHot {
  float corner[4][3];
  float normal_b[3];
  float normal_c[3];
  float normal_d[3];
  float inv_det;
  int probe[4];
  uint32_t revision;
  bool alive;
  bool usable;
  bool has_deleted_ref;
  bool degenerate;

  LightProbeTetraHot()
    : inv_det(0.0f), revision(0), alive(false), usable(false),
      has_deleted_ref(false), degenerate(true) {
    for (int i = 0; i < 4; ++i) {
      probe[i] = -1;
      for (int axis = 0; axis < 3; ++axis) {
        corner[i][axis] = 0.0f;
        normal_b[axis] = 0.0f;
        normal_c[axis] = 0.0f;
        normal_d[axis] = 0.0f;
      }
    }
  }
};

/**
 * Bit flags describing how a single probe query was resolved.
 */
enum LightProbeQueryFlag {
  LPQF_NONE = 0,
  // The point was inside (or on the boundary of) a tetrahedron.
  LPQF_IN_TETRA = 1 << 0,
  // The point was within the boundary epsilon of a tetrahedron face.
  LPQF_ON_BOUNDARY = 1 << 1,
  // The point was outside every tetrahedron; the out-of-bounds fallback ran.
  LPQF_OUTSIDE = 1 << 2,
  // Negative barycentric weights were clamped to zero and renormalized.
  LPQF_WEIGHTS_CLAMPED = 1 << 3,
  // The solved weights degenerated to all-zero (e.g. a degenerate tetra).
  LPQF_ZERO_WEIGHTS = 1 << 4,
  // A tetrahedron referenced a probe that has been deleted.
  LPQF_DELETED_REFERENCE = 1 << 5,
  // The result came from the nearest live probe instead of tetra interpolation.
  LPQF_NEAREST_PROBE_FALLBACK = 1 << 6,
  // The grid had no live probes at all; the ambient fallback color was used.
  LPQF_NO_PROBES = 1 << 7,
  // Temporal smoothing was applied to the interpolated color.
  LPQF_SMOOTHED = 1 << 8,
};

/**
 * Which fallback path produced a query result.
 */
enum LightProbeFallbackReason {
  LPFB_NONE = 0,
  // Continuous clamped barycentric interpolation on the nearest tetrahedron.
  LPFB_CLAMPED_TETRA = 1,
  // Nearest live probe wins (degenerate mesh / deleted references).
  LPFB_NEAREST_PROBE = 2,
  // Configured ambient color (no live probes).
  LPFB_AMBIENT = 3,
};

/**
 * A single light probe: a position in world (or grid-local) space and the
 * radiance/color sampled there.  Probe ids are stable indices into the
 * grid's probe table; deleting a probe leaves a tombstone so references in
 * tetrahedra can be detected as invalid.
 */
class EXPCL_PANDA_PGRAPH LightProbe {
PUBLISHED:
  LightProbe();
  LightProbe(int id, const LPoint3 &position, const LColor &color);
  LightProbe(int id, const LPoint3 &position, const LColor &color,
             const std::string &name);

  INLINE int get_id() const;
  INLINE void set_id(int id);
  INLINE LPoint3 get_position() const;
  INLINE void set_position(const LPoint3 &position);
  INLINE LColor get_color() const;
  INLINE void set_color(const LColor &color);
  INLINE std::string get_name() const;
  INLINE void set_name(const std::string &name);

  // True while the probe is still live; false after LightProbeGrid::remove_probe.
  INLINE bool is_alive() const;
  INLINE bool is_valid() const;
  INLINE uint32_t get_generation() const;

  void output(std::ostream &out) const;

public:
  int _id;
  LPoint3 _position;
  LColor _color;
  std::string _name;
  bool _alive;
  uint32_t _generation;
};

INLINE std::ostream &operator << (std::ostream &out, const LightProbe &probe) {
  probe.output(out);
  return out;
}

/**
 * One tetrahedron cell.  Its four corners are probe ids; the grid resolves
 * the current probe positions when evaluating barycentric weights.
 */
class EXPCL_PANDA_PGRAPH ProbeTetrahedron {
PUBLISHED:
  ProbeTetrahedron();
  ProbeTetrahedron(int id, int probe_id0, int probe_id1,
                   int probe_id2, int probe_id3);

  INLINE int get_id() const;
  INLINE int get_probe(int corner) const;
  INLINE void set_probe(int corner, int probe_id);
  INLINE int get_num_probes() const;
  INLINE bool has_probe(int probe_id) const;
  // Cached signed determinant det(b-a, c-a, d-a); zero for a degenerate tetra.
  INLINE PN_stdfloat get_volume6() const;
  INLINE bool is_degenerate() const;
  INLINE uint32_t get_revision() const;

  void output(std::ostream &out) const;

public:
  int _id;
  int _probe[4];
  PN_stdfloat _volume6;
  bool _degenerate;
  bool _alive;
  uint32_t _revision;

  friend class LightProbeGrid;
};

INLINE std::ostream &operator << (std::ostream &out, const ProbeTetrahedron &tet) {
  tet.output(out);
  return out;
}

/**
 * One probe/weight pair inside a ProbeQueryRecord.  Together the record's
 * four ProbeWeight entries are the "probe - weight" columns of the per-frame
 * query table.
 */
class EXPCL_PANDA_PGRAPH ProbeWeight {
PUBLISHED:
  ProbeWeight();
  ProbeWeight(int probe_id, PN_stdfloat weight);

  INLINE int get_probe_id() const;
  INLINE PN_stdfloat get_weight() const;
  INLINE void set_probe_id(int probe_id);
  INLINE void set_weight(PN_stdfloat weight);

public:
  int _probe_id;
  PN_stdfloat _weight;
};

/**
 * The resolved barycentric solution for one tetrahedron query, returned by
 * LightProbeGrid::solve_tetra_weights().  Raw weights are the signed
 * barycentric coordinates (negative outside the tetrahedron); clamped
 * weights are the non-negative, renormalized values used by the fallback.
 */
class EXPCL_PANDA_PGRAPH TetraWeightSolution {
PUBLISHED:
  TetraWeightSolution();

  // False when the tetrahedron has zero volume and no barycentric solution.
  INLINE bool is_valid() const;
  // True when every raw weight is >= -epsilon (point inside/on the tetra).
  INLINE bool is_inside() const;
  // True when the solved weights are all zero (degenerate geometry).
  INLINE bool is_all_zero() const;
  INLINE int get_negative_count() const;
  INLINE PN_stdfloat get_raw_weight(int index) const;
  INLINE PN_stdfloat get_clamped_weight(int index) const;
  INLINE PN_stdfloat get_sum() const;
  INLINE PN_stdfloat get_volume6() const;

public:
  bool _valid;
  bool _inside;
  bool _all_zero;
  int _negative_count;
  PN_stdfloat _raw[4];
  PN_stdfloat _clamped[4];
  PN_stdfloat _sum;
  PN_stdfloat _volume6;
};

/**
 * One row of ProbeQueryTable: the per-frame result for a single moving
 * object.  It records the object id, the queried position, the owning
 * tetrahedron id, the four probe/weight pairs, the interpolated raw and
 * smoothed colors, and the resolution/statistics flags.
 */
class EXPCL_PANDA_PGRAPH ProbeQueryRecord {
PUBLISHED:
  ProbeQueryRecord();

  INLINE int get_object_id() const;
  INLINE LPoint3 get_position() const;
  INLINE int get_tetra_id() const;
  INLINE uint32_t get_tetra_revision() const;
  INLINE uint32_t get_structure_version() const;
  INLINE int get_weight_count() const;

  ProbeWeight get_weight(int index) const;
  int get_probe_id(int index) const;
  PN_stdfloat get_weight_value(int index) const;

  // Raw tetrahedral interpolation before temporal smoothing.
  INLINE LColor get_raw_color() const;
  // Color after temporal smoothing; this is the value shading should use.
  INLINE LColor get_smoothed_color() const;
  // Convenience alias for get_smoothed_color().
  INLINE LColor get_color() const;

  INLINE unsigned int get_flags() const;
  INLINE bool has_flag(LightProbeQueryFlag flag) const;
  INLINE int get_fallback_reason() const;
  INLINE PN_stdfloat get_jump_delta() const;
  INLINE PN_stdfloat get_smoothed_jump_delta() const;
  INLINE bool is_valid() const;

  void output(std::ostream &out) const;

public:
  int _object_id;
  LPoint3 _position;
  int _tetra_id;
  uint32_t _tetra_revision;
  uint32_t _structure_version;
  ProbeWeight _weights[4];
  int _weight_count;
  LColor _raw_color;
  LColor _smoothed_color;
  unsigned int _flags;
  int _fallback_reason;
  PN_stdfloat _jump_delta;
  PN_stdfloat _smoothed_jump_delta;
  bool _valid;
};

INLINE std::ostream &operator << (std::ostream &out, const ProbeQueryRecord &record) {
  record.output(out);
  return out;
}

/**
 * Cumulative jump/invalidation statistics for a LightProbeGrid.  Counters
 * are updated by every per-frame table query and can be reset with reset().
 */
class EXPCL_PANDA_PGRAPH ProbeJumpStats {
PUBLISHED:
  ProbeJumpStats();
  void reset();

  INLINE uint64_t get_frame_count() const;
  INLINE uint64_t get_query_count() const;
  INLINE uint64_t get_inside_count() const;
  INLINE uint64_t get_boundary_count() const;
  INLINE uint64_t get_outside_count() const;
  INLINE uint64_t get_weight_clamp_count() const;
  INLINE uint64_t get_zero_weight_count() const;
  INLINE uint64_t get_deleted_probe_count() const;
  INLINE uint64_t get_nearest_probe_fallback_count() const;
  INLINE uint64_t get_ambient_fallback_count() const;
  INLINE uint64_t get_tetra_switch_count() const;
  INLINE uint64_t get_jump_count() const;
  INLINE uint64_t get_smoothed_jump_count() const;
  INLINE PN_stdfloat get_max_jump() const;
  INLINE PN_stdfloat get_max_smoothed_jump() const;
  INLINE PN_stdfloat get_last_jump() const;

  std::string format() const;
  void output(std::ostream &out) const;

public:
  uint64_t _frame_count;
  uint64_t _query_count;
  uint64_t _inside_count;
  uint64_t _boundary_count;
  uint64_t _outside_count;
  uint64_t _weight_clamp_count;
  uint64_t _zero_weight_count;
  uint64_t _deleted_probe_count;
  uint64_t _nearest_probe_fallback_count;
  uint64_t _ambient_fallback_count;
  uint64_t _tetra_switch_count;
  uint64_t _jump_count;
  uint64_t _smoothed_jump_count;
  PN_stdfloat _max_jump;
  PN_stdfloat _max_smoothed_jump;
  PN_stdfloat _last_jump;
};

INLINE std::ostream &operator << (std::ostream &out, const ProbeJumpStats &stats) {
  stats.output(out);
  return out;
}

/**
 * The per-frame "probe - position - weight - owning tetrahedron" table.
 *
 * Rows are object slots: resize() to the number of moving objects, then the
 * grid overwrites every row each frame via LightProbeGrid::update_queries().
 * The table is a ReferenceCount object so Python code can keep a handle to
 * it across frames; the grid owns the canonical instance.
 */
class EXPCL_PANDA_PGRAPH ProbeQueryTable : public ReferenceCount {
PUBLISHED:
  ProbeQueryTable();
  explicit ProbeQueryTable(int capacity);

  // Set the number of object rows.  Existing rows are preserved up to the new
  // size; new rows are default-constructed.
  void resize(int count);
  INLINE int size() const;
  void clear();

  // Returns a copy of one row (safe for Python and callers that outlive a
  // grid update).
  ProbeQueryRecord get_row(int index) const;

  // Flat field accessors for hot Python loops and benchmarks.
  int get_object_id(int index) const;
  LPoint3 get_position(int index) const;
  int get_tetra_id(int index) const;
  uint32_t get_structure_version(int index) const;
  int get_weight_count(int index) const;
  int get_probe_id(int row, int weight_index) const;
  PN_stdfloat get_weight(int row, int weight_index) const;
  LColor get_raw_color(int index) const;
  LColor get_smoothed_color(int index) const;
  LColor get_color(int index) const;
  unsigned int get_flags(int index) const;
  bool has_flag(int index, LightProbeQueryFlag flag) const;
  int get_fallback_reason(int index) const;
  PN_stdfloat get_jump_delta(int index) const;

  void output(std::ostream &out) const;

public:
  ProbeQueryRecord &row(int index);
  const ProbeQueryRecord &row(int index) const;

  pvector<ProbeQueryRecord> _rows;
};

INLINE std::ostream &operator << (std::ostream &out, const ProbeQueryTable &table) {
  table.output(out);
  return out;
}

/**
 * Light probe grid: manages probes and tetrahedra, runs the per-frame query
 * table, applies temporal smoothing, and collects jump/invalidation stats.
 *
 * Typical per-frame usage (Python):
 * @code
 *   grid = core.LightProbeGrid()
 *   p0 = grid.add_probe(core.LPoint3(0, 0, 0), core.LColor(1, 0, 0, 1))
 *   ...
 *   grid.add_tetrahedron(p0, p1, p2, p3)
 *   positions = core.PTA_LVecBase3.empty_array(num_objects)
 *   ...
 *   grid.update_queries(positions, dt)
 *   table = grid.get_table()
 *   color = table.get_smoothed_color(i)
 * @endcode
 *
 * The batch update is allocation-free on the hot path (the table and the
 * per-object smoothing state are pre-sized) and is designed to query 10k
 * objects in well under 1 ms in a release build.
 */
class EXPCL_PANDA_PGRAPH LightProbeGrid : public ReferenceCount {
PUBLISHED:
  LightProbeGrid();
  virtual ~LightProbeGrid();

  // ---- Probe management -------------------------------------------------

  int add_probe(const LPoint3 &position, const LColor &color,
                const std::string &name = std::string());
  int add_probe(const LightProbe &probe);

  // Removes a probe (tombstone).  Tetrahedra referencing it are detected as
  // invalid on the next query and the affected objects fall back.
  bool remove_probe(int probe_id);
  // Alias for remove_probe().
  bool delete_probe(int probe_id);
  void clear_probes();

  int get_num_probes() const;
  int get_num_deleted_probes() const;
  bool has_probe(int probe_id) const;
  bool is_probe_valid(int probe_id) const;
  LightProbe get_probe(int probe_id) const;

  void set_probe_position(int probe_id, const LPoint3 &position);
  void set_probe_color(int probe_id, const LColor &color);
  LPoint3 get_probe_position(int probe_id) const;
  LColor get_probe_color(int probe_id) const;

  // ---- Tetrahedron management -------------------------------------------

  int add_tetrahedron(int probe_id0, int probe_id1,
                      int probe_id2, int probe_id3);
  int add_tetrahedron(const ProbeTetrahedron &tetra);
  bool remove_tetrahedron(int tetra_id);
  void clear_tetrahedra();

  int get_num_tetrahedra() const;
  bool has_tetrahedron(int tetra_id) const;
  ProbeTetrahedron get_tetrahedron(int tetra_id) const;

  // ---- Configuration ----------------------------------------------------

  // Luma delta above which a frame-to-frame color change is counted as a jump.
  void set_jump_threshold(PN_stdfloat luma_delta);
  PN_stdfloat get_jump_threshold() const;

  // Temporal exponential smoothing of the interpolated color.  The time
  // constant tau is in seconds; set it to 0 (or disable) for raw output.
  void set_smoothing_enabled(bool enabled);
  bool get_smoothing_enabled() const;
  void set_smoothing_time(PN_stdfloat seconds);
  PN_stdfloat get_smoothing_time() const;

  // Barycentric tolerance (in weight units) for face/boundary classification.
  void set_boundary_epsilon(PN_stdfloat epsilon);
  PN_stdfloat get_boundary_epsilon() const;

  // Color used when no live probe can contribute (empty grid).
  void set_fallback_color(const LColor &color);
  LColor get_fallback_color() const;

  // Bumped on every probe/tetra add/remove/clear; rows stamp this value so a
  // consumer can detect that the table was built against a new structure.
  uint32_t get_structure_version() const;

  // Drop all per-object temporal smoothing history (e.g. after a teleport).
  void reset_temporal_state();

  // ---- Per-frame query table --------------------------------------------

  ProbeQueryTable *get_table();
  const ProbeQueryTable *get_table() const;
  void resize_table(int object_count);
  int get_table_size() const;

  // Query every position in the contiguous PTA array and refill the table.
  // Row i corresponds to object slot i (object id defaults to i).
  void update_queries(const PTA_LVecBase3 &positions,
                      PN_stdfloat dt = 1.0f / 60.0f);
  // Same, with explicit object ids (one per position).  Smoothing state is
  // still indexed by row slot so the hot path stays contiguous.
  void update_queries(const PTA_LVecBase3 &positions,
                      const PTA_int &object_ids,
                      PN_stdfloat dt = 1.0f / 60.0f);

  // Convenience single-object query with per-object temporal state keyed by
  // object id.  The batch update_queries() path is the performance-critical
  // one used for large object counts.
  ProbeQueryRecord query(int object_id, const LPoint3 &position,
                         PN_stdfloat dt = 1.0f / 60.0f);

  // ---- Statistics -------------------------------------------------------

  ProbeJumpStats get_jump_stats() const;
  void reset_jump_stats();

  // ---- Pure tetrahedral solver (also used by the query pipeline) ---------

  // Solve signed barycentric weights of p relative to tetra (a,b,c,d).
  // This is a stateless helper useful for direct boundary tests.
  static TetraWeightSolution solve_tetra_weights(
      const LPoint3 &p, const LPoint3 &a, const LPoint3 &b,
      const LPoint3 &c, const LPoint3 &d, PN_stdfloat epsilon);

  void output(std::ostream &out) const;

public:
  struct RowState {
    bool _has_prev;
    LColor _prev_raw;
    LColor _prev_smoothed;
    int _prev_tetra;

    RowState() : _has_prev(false), _prev_raw(0, 0, 0, 1),
                 _prev_smoothed(0, 0, 0, 1), _prev_tetra(-1) {}
  };

  PN_stdfloat compute_smooth_alpha(PN_stdfloat dt) const;
  void evaluate(const LPoint3 &position, int object_id,
                PN_stdfloat smooth_alpha, RowState &state,
                ProbeQueryRecord &record);
  void ensure_table(int count);
  void ensure_hot();
  void bump_structure_version();
  void recompute_tetra_geometry(ProbeTetrahedron &tetra) const;
  static PN_stdfloat luminance(const LColor &color);

  pvector<LightProbe> _probes;
  pvector<ProbeTetrahedron> _tetrahedra;
  pvector<LightProbeTetraHot> _hot;
  PT(ProbeQueryTable) _table;
  pvector<RowState> _row_states;
  pmap<int, RowState> _scalar_states;
  ProbeJumpStats _stats;

  uint32_t _structure_version;
  int _deleted_probe_total;
  bool _hot_dirty;
  PN_stdfloat _jump_threshold;
  bool _smoothing_enabled;
  PN_stdfloat _smoothing_time;
  PN_stdfloat _boundary_epsilon;
  LColor _fallback_color;
};

INLINE std::ostream &operator << (std::ostream &out, const LightProbeGrid &grid) {
  grid.output(out);
  return out;
}

// Inline accessors for the small value types.

INLINE int LightProbe::get_id() const { return _id; }
INLINE void LightProbe::set_id(int id) { _id = id; }
INLINE LPoint3 LightProbe::get_position() const { return _position; }
INLINE void LightProbe::set_position(const LPoint3 &position) { _position = position; }
INLINE LColor LightProbe::get_color() const { return _color; }
INLINE void LightProbe::set_color(const LColor &color) { _color = color; }
INLINE std::string LightProbe::get_name() const { return _name; }
INLINE void LightProbe::set_name(const std::string &name) { _name = name; }
INLINE bool LightProbe::is_alive() const { return _alive; }
INLINE bool LightProbe::is_valid() const { return _alive; }
INLINE uint32_t LightProbe::get_generation() const { return _generation; }

INLINE int ProbeTetrahedron::get_id() const { return _id; }
INLINE int ProbeTetrahedron::get_probe(int corner) const {
  return (corner >= 0 && corner < 4) ? _probe[corner] : -1;
}
INLINE void ProbeTetrahedron::set_probe(int corner, int probe_id) {
  if (corner >= 0 && corner < 4) {
    _probe[corner] = probe_id;
    ++_revision;
  }
}
INLINE int ProbeTetrahedron::get_num_probes() const { return 4; }
INLINE bool ProbeTetrahedron::has_probe(int probe_id) const {
  for (int i = 0; i < 4; ++i) {
    if (_probe[i] == probe_id) return true;
  }
  return false;
}
INLINE PN_stdfloat ProbeTetrahedron::get_volume6() const { return _volume6; }
INLINE bool ProbeTetrahedron::is_degenerate() const { return _degenerate; }
INLINE uint32_t ProbeTetrahedron::get_revision() const { return _revision; }

INLINE ProbeWeight::ProbeWeight() : _probe_id(-1), _weight(0) {}
INLINE ProbeWeight::ProbeWeight(int probe_id, PN_stdfloat weight)
  : _probe_id(probe_id), _weight(weight) {}
INLINE int ProbeWeight::get_probe_id() const { return _probe_id; }
INLINE PN_stdfloat ProbeWeight::get_weight() const { return _weight; }
INLINE void ProbeWeight::set_probe_id(int probe_id) { _probe_id = probe_id; }
INLINE void ProbeWeight::set_weight(PN_stdfloat weight) { _weight = weight; }

INLINE TetraWeightSolution::TetraWeightSolution()
  : _valid(false), _inside(false), _all_zero(true), _negative_count(0),
    _sum(0), _volume6(0) {
  for (int i = 0; i < 4; ++i) { _raw[i] = 0; _clamped[i] = 0; }
}
INLINE bool TetraWeightSolution::is_valid() const { return _valid; }
INLINE bool TetraWeightSolution::is_inside() const { return _inside; }
INLINE bool TetraWeightSolution::is_all_zero() const { return _all_zero; }
INLINE int TetraWeightSolution::get_negative_count() const { return _negative_count; }
INLINE PN_stdfloat TetraWeightSolution::get_raw_weight(int index) const {
  return (index >= 0 && index < 4) ? _raw[index] : 0;
}
INLINE PN_stdfloat TetraWeightSolution::get_clamped_weight(int index) const {
  return (index >= 0 && index < 4) ? _clamped[index] : 0;
}
INLINE PN_stdfloat TetraWeightSolution::get_sum() const { return _sum; }
INLINE PN_stdfloat TetraWeightSolution::get_volume6() const { return _volume6; }

INLINE int ProbeQueryRecord::get_object_id() const { return _object_id; }
INLINE LPoint3 ProbeQueryRecord::get_position() const { return _position; }
INLINE int ProbeQueryRecord::get_tetra_id() const { return _tetra_id; }
INLINE uint32_t ProbeQueryRecord::get_tetra_revision() const { return _tetra_revision; }
INLINE uint32_t ProbeQueryRecord::get_structure_version() const { return _structure_version; }
INLINE int ProbeQueryRecord::get_weight_count() const { return _weight_count; }
INLINE LColor ProbeQueryRecord::get_raw_color() const { return _raw_color; }
INLINE LColor ProbeQueryRecord::get_smoothed_color() const { return _smoothed_color; }
INLINE LColor ProbeQueryRecord::get_color() const { return _smoothed_color; }
INLINE unsigned int ProbeQueryRecord::get_flags() const { return _flags; }
INLINE bool ProbeQueryRecord::has_flag(LightProbeQueryFlag flag) const {
  return (_flags & static_cast<unsigned int>(flag)) != 0;
}
INLINE int ProbeQueryRecord::get_fallback_reason() const { return _fallback_reason; }
INLINE PN_stdfloat ProbeQueryRecord::get_jump_delta() const { return _jump_delta; }
INLINE PN_stdfloat ProbeQueryRecord::get_smoothed_jump_delta() const {
  return _smoothed_jump_delta;
}
INLINE bool ProbeQueryRecord::is_valid() const { return _valid; }

INLINE uint64_t ProbeJumpStats::get_frame_count() const { return _frame_count; }
INLINE uint64_t ProbeJumpStats::get_query_count() const { return _query_count; }
INLINE uint64_t ProbeJumpStats::get_inside_count() const { return _inside_count; }
INLINE uint64_t ProbeJumpStats::get_boundary_count() const { return _boundary_count; }
INLINE uint64_t ProbeJumpStats::get_outside_count() const { return _outside_count; }
INLINE uint64_t ProbeJumpStats::get_weight_clamp_count() const { return _weight_clamp_count; }
INLINE uint64_t ProbeJumpStats::get_zero_weight_count() const { return _zero_weight_count; }
INLINE uint64_t ProbeJumpStats::get_deleted_probe_count() const { return _deleted_probe_count; }
INLINE uint64_t ProbeJumpStats::get_nearest_probe_fallback_count() const {
  return _nearest_probe_fallback_count;
}
INLINE uint64_t ProbeJumpStats::get_ambient_fallback_count() const {
  return _ambient_fallback_count;
}
INLINE uint64_t ProbeJumpStats::get_tetra_switch_count() const { return _tetra_switch_count; }
INLINE uint64_t ProbeJumpStats::get_jump_count() const { return _jump_count; }
INLINE uint64_t ProbeJumpStats::get_smoothed_jump_count() const {
  return _smoothed_jump_count;
}
INLINE PN_stdfloat ProbeJumpStats::get_max_jump() const { return _max_jump; }
INLINE PN_stdfloat ProbeJumpStats::get_max_smoothed_jump() const {
  return _max_smoothed_jump;
}
INLINE PN_stdfloat ProbeJumpStats::get_last_jump() const { return _last_jump; }

INLINE int ProbeQueryTable::size() const { return static_cast<int>(_rows.size()); }

#endif // LIGHTPROBEGRID_H
