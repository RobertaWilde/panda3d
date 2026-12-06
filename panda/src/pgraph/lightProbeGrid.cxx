/**
 * Implementation of the light probe grid tetrahedral interpolation,
 * per-frame query table, temporal smoothing and jump statistics.
 */

#include "lightProbeGrid.h"

#include "config_pgraph.h"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

using std::max;
using std::min;

namespace {

const double DegenerateDetEpsilon = 1e-12;

struct Barycentric {
  double raw[4];
  double determinant;
};

// Signed barycentric coordinates of p with respect to tetrahedron
// (a, b, c, d).  The coordinates satisfy raw[0] + ... + raw[3] == 1 for
// every non-degenerate tetrahedron, including points outside it (in which
// case one or more coordinates are negative).
Barycentric compute_barycentric(const LPoint3 &p, const LPoint3 &a,
                                const LPoint3 &b, const LPoint3 &c,
                                const LPoint3 &d) {
  const double px = p[0], py = p[1], pz = p[2];

  const double bax = b[0] - a[0], bay = b[1] - a[1], baz = b[2] - a[2];
  const double cax = c[0] - a[0], cay = c[1] - a[1], caz = c[2] - a[2];
  const double dax = d[0] - a[0], day = d[1] - a[1], daz = d[2] - a[2];

  // D = det(b-a, c-a, d-a) = (b-a) . ((c-a) x (d-a)).
  const double cx = cay * daz - caz * day;
  const double cy = caz * dax - cax * daz;
  const double cz = cax * day - cay * dax;
  const double det = bax * cx + bay * cy + baz * cz;

  Barycentric result;
  result.determinant = det;
  if (std::fabs(det) <= DegenerateDetEpsilon) {
    for (int i = 0; i < 4; ++i) {
      result.raw[i] = 0.0;
    }
    return result;
  }

  // lambda_a = det(b-p, c-p, d-p) / D
  const double bpx = b[0] - px, bpy = b[1] - py, bpz = b[2] - pz;
  const double cpx = c[0] - px, cpy = c[1] - py, cpz = c[2] - pz;
  const double dpx = d[0] - px, dpy = d[1] - py, dpz = d[2] - pz;
  const double nax = cpy * dpz - cpz * dpy;
  const double nay = cpz * dpx - cpx * dpz;
  const double naz = cpx * dpy - cpy * dpx;
  result.raw[0] = (bpx * nax + bpy * nay + bpz * naz) / det;

  // lambda_b = det(p-a, c-a, d-a) / D
  const double pax = px - a[0], pay = py - a[1], paz = pz - a[2];
  result.raw[1] = (pax * cx + pay * cy + paz * cz) / det;

  // lambda_c = det(b-a, p-a, d-a) / D
  const double qcx = pay * daz - paz * day;
  const double qcy = paz * dax - pax * daz;
  const double qcz = pax * day - pay * dax;
  result.raw[2] = (bax * qcx + bay * qcy + baz * qcz) / det;

  // lambda_d = det(b-a, c-a, p-a) / D
  const double rdx = cay * paz - caz * pay;
  const double rdy = caz * pax - cax * paz;
  const double rdz = cax * pay - cay * pax;
  result.raw[3] = (bax * rdx + bay * rdy + baz * rdz) / det;

  return result;
}

PN_stdfloat color_luma(const LColor &color) {
  return static_cast<PN_stdfloat>(
      0.2126 * color[0] + 0.7152 * color[1] + 0.0722 * color[2]);
}

// Clamp negative barycentric coordinates to zero and renormalize for the
// per-frame hot path.  At a tetrahedron face the clamped weights equal the
// unclamped face weights, so the result is continuous across the boundary.
void clamp_and_normalize_f(const float raw[4], float out[4],
                           bool &clamped, bool &all_zero) {
  float clamped_sum = 0.0f;
  bool saw_negative = false;
  for (int i = 0; i < 4; ++i) {
    if (raw[i] < 0.0f) {
      saw_negative = true;
    }
    clamped_sum += max(0.0f, raw[i]);
  }
  clamped = saw_negative;
  if (!std::isfinite(clamped_sum) || clamped_sum <= 1e-12f) {
    all_zero = true;
    for (int i = 0; i < 4; ++i) {
      out[i] = 0.0f;
    }
    return;
  }
  all_zero = false;
  const float inverse_sum = 1.0f / clamped_sum;
  for (int i = 0; i < 4; ++i) {
    out[i] = max(0.0f, raw[i]) * inverse_sum;
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// LightProbe
// ---------------------------------------------------------------------------

LightProbe::LightProbe()
  : _id(-1), _position(0.0f, 0.0f, 0.0f), _color(1.0f, 1.0f, 1.0f, 1.0f),
    _alive(false), _generation(0) {
}

LightProbe::LightProbe(int id, const LPoint3 &position, const LColor &color)
  : _id(id), _position(position), _color(color), _name(), _alive(true),
    _generation(1) {
}

LightProbe::LightProbe(int id, const LPoint3 &position, const LColor &color,
                       const std::string &name)
  : _id(id), _position(position), _color(color), _name(name), _alive(true),
    _generation(1) {
}

void LightProbe::output(std::ostream &out) const {
  out << "LightProbe(id=" << _id << ", position=" << _position
      << ", color=" << _color << ", alive=" << (_alive ? "true" : "false")
      << ", name=\"" << _name << "\")";
}

// ---------------------------------------------------------------------------
// ProbeTetrahedron
// ---------------------------------------------------------------------------

ProbeTetrahedron::ProbeTetrahedron()
  : _id(-1), _volume6(0.0f), _degenerate(true), _alive(false), _revision(0) {
  for (int i = 0; i < 4; ++i) {
    _probe[i] = -1;
  }
}

ProbeTetrahedron::ProbeTetrahedron(int id, int probe_id0, int probe_id1,
                                    int probe_id2, int probe_id3)
  : _id(id), _volume6(0.0f), _degenerate(true), _alive(true),
    _revision(1) {
  _probe[0] = probe_id0;
  _probe[1] = probe_id1;
  _probe[2] = probe_id2;
  _probe[3] = probe_id3;
}

void ProbeTetrahedron::output(std::ostream &out) const {
  out << "ProbeTetrahedron(id=" << _id << ", probes=(" << _probe[0] << ", "
      << _probe[1] << ", " << _probe[2] << ", " << _probe[3]
      << "), volume6=" << _volume6
      << ", degenerate=" << (_degenerate ? "true" : "false")
      << ", alive=" << (_alive ? "true" : "false") << ')';
}

// ---------------------------------------------------------------------------
// TetraWeightSolution
// ---------------------------------------------------------------------------

TetraWeightSolution LightProbeGrid::solve_tetra_weights(
    const LPoint3 &p, const LPoint3 &a, const LPoint3 &b,
    const LPoint3 &c, const LPoint3 &d, PN_stdfloat epsilon) {
  TetraWeightSolution solution;
  const LPoint3 corners[4] = {a, b, c, d};
  Barycentric bary = compute_barycentric(p, a, b, c, d);
  solution._volume6 = static_cast<PN_stdfloat>(bary.determinant);

  if (std::fabs(bary.determinant) <= DegenerateDetEpsilon) {
    solution._valid = false;
    solution._all_zero = true;
    return solution;
  }

  solution._valid = true;
  solution._inside = true;
  bool all_zero = true;
  double clamped_sum = 0.0;
  for (int i = 0; i < 4; ++i) {
    const double raw = bary.raw[i];
    solution._raw[i] = static_cast<PN_stdfloat>(raw);
    if (raw < -static_cast<double>(epsilon)) {
      solution._inside = false;
      ++solution._negative_count;
    }
    if (std::fabs(raw) > 1e-9) {
      all_zero = false;
    }
    clamped_sum += max(0.0, raw);
    solution._clamped[i] = static_cast<PN_stdfloat>(max(0.0, raw));
  }
  if (clamped_sum > 1e-12) {
    for (int i = 0; i < 4; ++i) {
      solution._clamped[i] =
          static_cast<PN_stdfloat>(max(0.0, bary.raw[i]) / clamped_sum);
    }
    solution._sum = 1.0f;
  } else {
    all_zero = true;
    solution._sum = 0.0f;
    for (int i = 0; i < 4; ++i) {
      solution._clamped[i] = 0;
    }
  }
  solution._all_zero = all_zero;
  return solution;
}

// ---------------------------------------------------------------------------
// ProbeQueryRecord
// ---------------------------------------------------------------------------

ProbeQueryRecord::ProbeQueryRecord()
  : _object_id(-1), _position(0.0f, 0.0f, 0.0f), _tetra_id(-1),
    _tetra_revision(0), _structure_version(0), _weight_count(0),
    _raw_color(0.0f, 0.0f, 0.0f, 1.0f),
    _smoothed_color(0.0f, 0.0f, 0.0f, 1.0f), _flags(LPQF_NONE),
    _fallback_reason(LPFB_NONE), _jump_delta(0.0f),
    _smoothed_jump_delta(0.0f), _valid(false) {
  for (int i = 0; i < 4; ++i) {
    _weights[i] = ProbeWeight();
  }
}

ProbeWeight ProbeQueryRecord::get_weight(int index) const {
  if (index >= 0 && index < _weight_count && index < 4) {
    return _weights[index];
  }
  return ProbeWeight();
}

int ProbeQueryRecord::get_probe_id(int index) const {
  if (index >= 0 && index < _weight_count && index < 4) {
    return _weights[index]._probe_id;
  }
  return -1;
}

PN_stdfloat ProbeQueryRecord::get_weight_value(int index) const {
  if (index >= 0 && index < _weight_count && index < 4) {
    return _weights[index]._weight;
  }
  return 0.0f;
}

void ProbeQueryRecord::output(std::ostream &out) const {
  out << "ProbeQueryRecord(object=" << _object_id << ", position="
      << _position << ", tetra=" << _tetra_id
      << ", structure_version=" << _structure_version
      << ", weights=";
  for (int i = 0; i < _weight_count; ++i) {
    if (i > 0) out << ' ';
    out << '(' << _weights[i]._probe_id << ':' << _weights[i]._weight << ')';
  }
  out << ", raw=" << _raw_color << ", smoothed=" << _smoothed_color
      << ", flags=0x" << std::hex << _flags << std::dec
      << ", jump=" << _jump_delta << ')';
}

// ---------------------------------------------------------------------------
// ProbeJumpStats
// ---------------------------------------------------------------------------

ProbeJumpStats::ProbeJumpStats() {
  reset();
}

void ProbeJumpStats::reset() {
  _frame_count = 0;
  _query_count = 0;
  _inside_count = 0;
  _boundary_count = 0;
  _outside_count = 0;
  _weight_clamp_count = 0;
  _zero_weight_count = 0;
  _deleted_probe_count = 0;
  _nearest_probe_fallback_count = 0;
  _ambient_fallback_count = 0;
  _tetra_switch_count = 0;
  _jump_count = 0;
  _smoothed_jump_count = 0;
  _max_jump = 0.0f;
  _max_smoothed_jump = 0.0f;
  _last_jump = 0.0f;
}

std::string ProbeJumpStats::format() const {
  std::ostringstream out;
  out << std::fixed << std::setprecision(5);
  out << "ProbeJumpStats(frames=" << _frame_count
      << ", queries=" << _query_count
      << ", inside=" << _inside_count
      << ", boundary=" << _boundary_count
      << ", outside=" << _outside_count
      << ", weight_clamped=" << _weight_clamp_count
      << ", zero_weights=" << _zero_weight_count
      << ", deleted_probe_hits=" << _deleted_probe_count
      << ", nearest_probe_fallback=" << _nearest_probe_fallback_count
      << ", ambient_fallback=" << _ambient_fallback_count
      << ", tetra_switches=" << _tetra_switch_count
      << ", jumps=" << _jump_count
      << ", smoothed_jumps=" << _smoothed_jump_count
      << ", max_jump=" << _max_jump
      << ", max_smoothed_jump=" << _max_smoothed_jump
      << ", last_jump=" << _last_jump << ')';
  return out.str();
}

void ProbeJumpStats::output(std::ostream &out) const {
  out << format();
}

// ---------------------------------------------------------------------------
// ProbeQueryTable
// ---------------------------------------------------------------------------

ProbeQueryTable::ProbeQueryTable() : ReferenceCount() {
}

ProbeQueryTable::ProbeQueryTable(int capacity) : ReferenceCount() {
  if (capacity > 0) {
    resize(capacity);
  }
}

void ProbeQueryTable::resize(int count) {
  if (count < 0) {
    count = 0;
  }
  _rows.resize(count);
}

void ProbeQueryTable::clear() {
  _rows.clear();
}

ProbeQueryRecord &ProbeQueryTable::row(int index) {
  return _rows[index];
}

const ProbeQueryRecord &ProbeQueryTable::row(int index) const {
  return _rows[index];
}

ProbeQueryRecord ProbeQueryTable::get_row(int index) const {
  if (index >= 0 && index < static_cast<int>(_rows.size())) {
    return _rows[index];
  }
  return ProbeQueryRecord();
}

int ProbeQueryTable::get_object_id(int index) const {
  return get_row(index).get_object_id();
}

LPoint3 ProbeQueryTable::get_position(int index) const {
  return get_row(index).get_position();
}

int ProbeQueryTable::get_tetra_id(int index) const {
  return get_row(index).get_tetra_id();
}

uint32_t ProbeQueryTable::get_structure_version(int index) const {
  return get_row(index).get_structure_version();
}

int ProbeQueryTable::get_weight_count(int index) const {
  return get_row(index).get_weight_count();
}

int ProbeQueryTable::get_probe_id(int row_index, int weight_index) const {
  return get_row(row_index).get_probe_id(weight_index);
}

PN_stdfloat ProbeQueryTable::get_weight(int row_index, int weight_index) const {
  return get_row(row_index).get_weight_value(weight_index);
}

LColor ProbeQueryTable::get_raw_color(int index) const {
  return get_row(index).get_raw_color();
}

LColor ProbeQueryTable::get_smoothed_color(int index) const {
  return get_row(index).get_smoothed_color();
}

LColor ProbeQueryTable::get_color(int index) const {
  return get_row(index).get_color();
}

unsigned int ProbeQueryTable::get_flags(int index) const {
  return get_row(index).get_flags();
}

bool ProbeQueryTable::has_flag(int index, LightProbeQueryFlag flag) const {
  return get_row(index).has_flag(flag);
}

int ProbeQueryTable::get_fallback_reason(int index) const {
  return get_row(index).get_fallback_reason();
}

PN_stdfloat ProbeQueryTable::get_jump_delta(int index) const {
  return get_row(index).get_jump_delta();
}

void ProbeQueryTable::output(std::ostream &out) const {
  out << "ProbeQueryTable(rows=" << _rows.size() << ")";
  for (size_t i = 0; i < _rows.size(); ++i) {
    out << "\n  [" << i << "] " << _rows[i];
  }
}

// ---------------------------------------------------------------------------
// LightProbeGrid
// ---------------------------------------------------------------------------

LightProbeGrid::LightProbeGrid()
  : ReferenceCount(), _table(new ProbeQueryTable()), _structure_version(0),
    _deleted_probe_total(0), _hot_dirty(true), _jump_threshold(0.05f),
    _smoothing_enabled(true), _smoothing_time(0.08f),
    _boundary_epsilon(1e-5f),
    _fallback_color(0.0f, 0.0f, 0.0f, 1.0f) {
}

LightProbeGrid::~LightProbeGrid() {
}

void LightProbeGrid::bump_structure_version() {
  ++_structure_version;
  _hot_dirty = true;
}

void LightProbeGrid::ensure_hot() {
  if (!_hot_dirty) {
    return;
  }
  _hot.resize(_tetrahedra.size());
  for (int ti = 0; ti < static_cast<int>(_tetrahedra.size()); ++ti) {
    const ProbeTetrahedron &tetra = _tetrahedra[ti];
    LightProbeTetraHot &hot = _hot[ti];
    hot = LightProbeTetraHot();
    hot.revision = tetra._revision;
    hot.alive = tetra._alive;
    for (int k = 0; k < 4; ++k) {
      hot.probe[k] = tetra._probe[k];
    }
    if (!tetra._alive) {
      continue;
    }

    bool references_live_probes = true;
    for (int k = 0; k < 4; ++k) {
      int pid = tetra._probe[k];
      if (pid < 0 || pid >= static_cast<int>(_probes.size()) ||
          !_probes[pid]._alive) {
        references_live_probes = false;
        break;
      }
    }
    hot.has_deleted_ref = !references_live_probes;
    if (!references_live_probes) {
      continue;
    }

    for (int k = 0; k < 4; ++k) {
      const LPoint3 &position = _probes[tetra._probe[k]]._position;
      hot.corner[k][0] = position[0];
      hot.corner[k][1] = position[1];
      hot.corner[k][2] = position[2];
    }

    const float ax = hot.corner[0][0], ay = hot.corner[0][1],
                az = hot.corner[0][2];
    float e1[3] = {hot.corner[1][0] - ax, hot.corner[1][1] - ay,
                   hot.corner[1][2] - az};
    float e2[3] = {hot.corner[2][0] - ax, hot.corner[2][1] - ay,
                   hot.corner[2][2] - az};
    float e3[3] = {hot.corner[3][0] - ax, hot.corner[3][1] - ay,
                   hot.corner[3][2] - az};

    // n_b = e2 x e3, n_c = e3 x e1, n_d = e1 x e2.
    hot.normal_b[0] = e2[1] * e3[2] - e2[2] * e3[1];
    hot.normal_b[1] = e2[2] * e3[0] - e2[0] * e3[2];
    hot.normal_b[2] = e2[0] * e3[1] - e2[1] * e3[0];
    hot.normal_c[0] = e3[1] * e1[2] - e3[2] * e1[1];
    hot.normal_c[1] = e3[2] * e1[0] - e3[0] * e1[2];
    hot.normal_c[2] = e3[0] * e1[1] - e3[1] * e1[0];
    hot.normal_d[0] = e1[1] * e2[2] - e1[2] * e2[1];
    hot.normal_d[1] = e1[2] * e2[0] - e1[0] * e2[2];
    hot.normal_d[2] = e1[0] * e2[1] - e1[1] * e2[0];

    const float determinant =
        e1[0] * hot.normal_b[0] + e1[1] * hot.normal_b[1] +
        e1[2] * hot.normal_b[2];
    hot.degenerate = std::fabs(determinant) <= 1e-12f;
    hot.usable = !hot.degenerate;
    if (hot.usable) {
      hot.inv_det = 1.0f / determinant;
    }
  }
  _hot_dirty = false;
}

void LightProbeGrid::ensure_table(int count) {
  if (_table == nullptr) {
    _table = new ProbeQueryTable();
  }
  if (_table->size() != count) {
    _table->resize(count);
  }
  if (static_cast<int>(_row_states.size()) != count) {
    _row_states.resize(count);
  }
}

PN_stdfloat LightProbeGrid::luminance(const LColor &color) {
  return color_luma(color);
}

PN_stdfloat LightProbeGrid::compute_smooth_alpha(PN_stdfloat dt) const {
  if (!_smoothing_enabled || _smoothing_time <= 0.0f || dt <= 0.0f) {
    return 0.0f;
  }
  PN_stdfloat alpha = static_cast<PN_stdfloat>(
      1.0 - std::exp(-static_cast<double>(dt) /
                     static_cast<double>(_smoothing_time)));
  return max(0.0f, min(1.0f, alpha));
}

void LightProbeGrid::recompute_tetra_geometry(ProbeTetrahedron &tetra) const {
  bool refs_ok = true;
  LPoint3 corners[4];
  for (int i = 0; i < 4; ++i) {
    int pid = tetra._probe[i];
    if (pid < 0 || pid >= static_cast<int>(_probes.size()) ||
        !_probes[pid]._alive) {
      refs_ok = false;
      break;
    }
    corners[i] = _probes[pid]._position;
  }
  if (!refs_ok) {
    tetra._volume6 = 0.0f;
    tetra._degenerate = true;
    return;
  }
  const double bax = corners[1][0] - corners[0][0];
  const double bay = corners[1][1] - corners[0][1];
  const double baz = corners[1][2] - corners[0][2];
  const double cax = corners[2][0] - corners[0][0];
  const double cay = corners[2][1] - corners[0][1];
  const double caz = corners[2][2] - corners[0][2];
  const double dax = corners[3][0] - corners[0][0];
  const double day = corners[3][1] - corners[0][1];
  const double daz = corners[3][2] - corners[0][2];
  const double cx = cay * daz - caz * day;
  const double cy = caz * dax - cax * daz;
  const double cz = cax * day - cay * dax;
  const double det = bax * cx + bay * cy + baz * cz;
  tetra._volume6 = static_cast<PN_stdfloat>(det);
  tetra._degenerate = std::fabs(det) <= DegenerateDetEpsilon;
}

// ---- Probe management -----------------------------------------------------

int LightProbeGrid::add_probe(const LPoint3 &position, const LColor &color,
                              const std::string &name) {
  int id = static_cast<int>(_probes.size());
  _probes.push_back(LightProbe(id, position, color, name));
  bump_structure_version();
  return id;
}

int LightProbeGrid::add_probe(const LightProbe &probe) {
  LightProbe copy = probe;
  copy._id = static_cast<int>(_probes.size());
  copy._alive = true;
  ++copy._generation;
  _probes.push_back(copy);
  bump_structure_version();
  return copy._id;
}

bool LightProbeGrid::remove_probe(int probe_id) {
  if (probe_id < 0 || probe_id >= static_cast<int>(_probes.size()) ||
      !_probes[probe_id]._alive) {
    return false;
  }
  _probes[probe_id]._alive = false;
  ++_probes[probe_id]._generation;
  ++_deleted_probe_total;
  bump_structure_version();
  return true;
}

bool LightProbeGrid::delete_probe(int probe_id) {
  return remove_probe(probe_id);
}

void LightProbeGrid::clear_probes() {
  _probes.clear();
  _deleted_probe_total = 0;
  bump_structure_version();
}

int LightProbeGrid::get_num_probes() const {
  int count = 0;
  for (const LightProbe &probe : _probes) {
    if (probe._alive) {
      ++count;
    }
  }
  return count;
}

int LightProbeGrid::get_num_deleted_probes() const {
  return _deleted_probe_total;
}

bool LightProbeGrid::has_probe(int probe_id) const {
  return probe_id >= 0 && probe_id < static_cast<int>(_probes.size());
}

bool LightProbeGrid::is_probe_valid(int probe_id) const {
  return has_probe(probe_id) && _probes[probe_id]._alive;
}

LightProbe LightProbeGrid::get_probe(int probe_id) const {
  if (has_probe(probe_id)) {
    return _probes[probe_id];
  }
  LightProbe missing;
  missing._id = probe_id;
  missing._alive = false;
  return missing;
}

void LightProbeGrid::set_probe_position(int probe_id, const LPoint3 &position) {
  if (!has_probe(probe_id)) {
    return;
  }
  _probes[probe_id]._position = position;
  bump_structure_version();
  for (ProbeTetrahedron &tetra : _tetrahedra) {
    if (tetra._alive && tetra.has_probe(probe_id)) {
      recompute_tetra_geometry(tetra);
    }
  }
}

void LightProbeGrid::set_probe_color(int probe_id, const LColor &color) {
  if (has_probe(probe_id)) {
    _probes[probe_id]._color = color;
    bump_structure_version();
  }
}

LPoint3 LightProbeGrid::get_probe_position(int probe_id) const {
  if (has_probe(probe_id)) {
    return _probes[probe_id]._position;
  }
  return LPoint3(0, 0, 0);
}

LColor LightProbeGrid::get_probe_color(int probe_id) const {
  if (has_probe(probe_id)) {
    return _probes[probe_id]._color;
  }
  return LColor(0, 0, 0, 1);
}

// ---- Tetrahedron management ----------------------------------------------

int LightProbeGrid::add_tetrahedron(int probe_id0, int probe_id1,
                                    int probe_id2, int probe_id3) {
  int id = static_cast<int>(_tetrahedra.size());
  ProbeTetrahedron tetra(id, probe_id0, probe_id1, probe_id2, probe_id3);
  recompute_tetra_geometry(tetra);
  _tetrahedra.push_back(tetra);
  bump_structure_version();
  return id;
}

int LightProbeGrid::add_tetrahedron(const ProbeTetrahedron &tetra) {
  ProbeTetrahedron copy = tetra;
  copy._id = static_cast<int>(_tetrahedra.size());
  copy._alive = true;
  ++copy._revision;
  recompute_tetra_geometry(copy);
  _tetrahedra.push_back(copy);
  bump_structure_version();
  return copy._id;
}

bool LightProbeGrid::remove_tetrahedron(int tetra_id) {
  if (tetra_id < 0 || tetra_id >= static_cast<int>(_tetrahedra.size()) ||
      !_tetrahedra[tetra_id]._alive) {
    return false;
  }
  _tetrahedra[tetra_id]._alive = false;
  bump_structure_version();
  return true;
}

void LightProbeGrid::clear_tetrahedra() {
  _tetrahedra.clear();
  bump_structure_version();
}

int LightProbeGrid::get_num_tetrahedra() const {
  int count = 0;
  for (const ProbeTetrahedron &tetra : _tetrahedra) {
    if (tetra._alive) {
      ++count;
    }
  }
  return count;
}

bool LightProbeGrid::has_tetrahedron(int tetra_id) const {
  return tetra_id >= 0 && tetra_id < static_cast<int>(_tetrahedra.size());
}

ProbeTetrahedron LightProbeGrid::get_tetrahedron(int tetra_id) const {
  if (has_tetrahedron(tetra_id)) {
    return _tetrahedra[tetra_id];
  }
  return ProbeTetrahedron();
}

// ---- Configuration --------------------------------------------------------

void LightProbeGrid::set_jump_threshold(PN_stdfloat luma_delta) {
  _jump_threshold = luma_delta < 0 ? 0 : luma_delta;
}

PN_stdfloat LightProbeGrid::get_jump_threshold() const {
  return _jump_threshold;
}

void LightProbeGrid::set_smoothing_enabled(bool enabled) {
  _smoothing_enabled = enabled;
}

bool LightProbeGrid::get_smoothing_enabled() const {
  return _smoothing_enabled;
}

void LightProbeGrid::set_smoothing_time(PN_stdfloat seconds) {
  _smoothing_time = seconds < 0 ? 0 : seconds;
}

PN_stdfloat LightProbeGrid::get_smoothing_time() const {
  return _smoothing_time;
}

void LightProbeGrid::set_boundary_epsilon(PN_stdfloat epsilon) {
  _boundary_epsilon = epsilon < 0 ? 0 : epsilon;
}

PN_stdfloat LightProbeGrid::get_boundary_epsilon() const {
  return _boundary_epsilon;
}

void LightProbeGrid::set_fallback_color(const LColor &color) {
  _fallback_color = color;
}

LColor LightProbeGrid::get_fallback_color() const {
  return _fallback_color;
}

uint32_t LightProbeGrid::get_structure_version() const {
  return _structure_version;
}

void LightProbeGrid::reset_temporal_state() {
  _row_states.clear();
  _scalar_states.clear();
}

// ---- Statistics -----------------------------------------------------------

ProbeJumpStats LightProbeGrid::get_jump_stats() const {
  return _stats;
}

void LightProbeGrid::reset_jump_stats() {
  _stats.reset();
}

// ---- Table / per-frame query ---------------------------------------------

ProbeQueryTable *LightProbeGrid::get_table() {
  if (_table == nullptr) {
    _table = new ProbeQueryTable();
  }
  return _table;
}

const ProbeQueryTable *LightProbeGrid::get_table() const {
  return _table;
}

void LightProbeGrid::resize_table(int object_count) {
  ensure_table(object_count);
}

int LightProbeGrid::get_table_size() const {
  return _table != nullptr ? _table->size() : 0;
}

void LightProbeGrid::evaluate(const LPoint3 &position, int object_id,
                              PN_stdfloat smooth_alpha, RowState &state,
                              ProbeQueryRecord &record) {
  record = ProbeQueryRecord();
  record._object_id = object_id;
  record._position = position;
  record._structure_version = _structure_version;
  record._valid = true;
  ++_stats._query_count;

  int live_probe_count = 0;
  for (const LightProbe &probe : _probes) {
    if (probe._alive) {
      ++live_probe_count;
    }
  }

  if (live_probe_count == 0) {
    record._flags |= LPQF_NO_PROBES;
    record._fallback_reason = LPFB_AMBIENT;
    record._raw_color = _fallback_color;
    _stats._ambient_fallback_count++;
  } else {
    int best_tetra = -1;
    bool best_contained = false;
    float best_score = 0.0f;
    float best_raw[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    uint32_t best_revision = 0;
    bool saw_degenerate = false;
    bool saw_deleted_reference = false;
    const float boundary_epsilon = _boundary_epsilon;

    for (int ti = 0; ti < static_cast<int>(_hot.size()); ++ti) {
      const LightProbeTetraHot &hot = _hot[ti];
      if (!hot.alive) {
        continue;
      }
      if (!hot.usable) {
        if (hot.has_deleted_ref) {
          saw_deleted_reference = true;
        }
        if (hot.degenerate) {
          saw_degenerate = true;
        }
        continue;
      }

      const float qx = position[0] - hot.corner[0][0];
      const float qy = position[1] - hot.corner[0][1];
      const float qz = position[2] - hot.corner[0][2];

      const float weight_b =
          (qx * hot.normal_b[0] + qy * hot.normal_b[1] +
           qz * hot.normal_b[2]) * hot.inv_det;
      const float weight_c =
          (qx * hot.normal_c[0] + qy * hot.normal_c[1] +
           qz * hot.normal_c[2]) * hot.inv_det;
      const float weight_d =
          (qx * hot.normal_d[0] + qy * hot.normal_d[1] +
           qz * hot.normal_d[2]) * hot.inv_det;
      const float raw[4] = {
          1.0f - weight_b - weight_c - weight_d,
          weight_b, weight_c, weight_d};

      float minimum_weight = raw[0];
      float outside_mass = 0.0f;
      for (int k = 0; k < 4; ++k) {
        minimum_weight = min(minimum_weight, raw[k]);
        outside_mass += max(0.0f, -raw[k]);
      }

      const bool contained = minimum_weight >= -boundary_epsilon;
      if (contained) {
        if (best_tetra == -1 || !best_contained) {
          best_tetra = ti;
          best_contained = true;
          best_score = outside_mass;
          best_revision = hot.revision;
          for (int k = 0; k < 4; ++k) {
            best_raw[k] = raw[k];
          }
        }
      } else if (!best_contained) {
        if (best_tetra == -1 || outside_mass < best_score) {
          best_tetra = ti;
          best_contained = false;
          best_score = outside_mass;
          best_revision = hot.revision;
          for (int k = 0; k < 4; ++k) {
            best_raw[k] = raw[k];
          }
        }
      }
    }

    bool resolved = false;

    if (best_tetra != -1) {
      const LightProbeTetraHot &best_hot = _hot[best_tetra];
      record._tetra_id = best_tetra;
      record._tetra_revision = best_revision;

      PN_stdfloat weights[4];
      bool clamped = false;
      bool all_zero = false;
      clamp_and_normalize_f(best_raw, weights, clamped, all_zero);

      if (!all_zero) {
        record._weight_count = 4;
        PN_stdfloat red = 0, green = 0, blue = 0, alpha = 0;
        float minimum_weight = best_raw[0];
        for (int k = 0; k < 4; ++k) {
          int pid = best_hot.probe[k];
          record._weights[k] =
              ProbeWeight(pid, static_cast<PN_stdfloat>(weights[k]));
          const LColor &probe_color = _probes[pid]._color;
          red += weights[k] * probe_color[0];
          green += weights[k] * probe_color[1];
          blue += weights[k] * probe_color[2];
          alpha += weights[k] * probe_color[3];
          minimum_weight = min(minimum_weight, best_raw[k]);
        }
        record._raw_color.set(red, green, blue, alpha);
        resolved = true;

        if (best_contained) {
          record._flags |= LPQF_IN_TETRA;
          ++_stats._inside_count;
          if (minimum_weight <= static_cast<double>(_boundary_epsilon)) {
            record._flags |= LPQF_ON_BOUNDARY;
            ++_stats._boundary_count;
          }
        } else {
          record._flags |= LPQF_OUTSIDE;
          record._fallback_reason = LPFB_CLAMPED_TETRA;
          ++_stats._outside_count;
        }
        if (clamped) {
          record._flags |= LPQF_WEIGHTS_CLAMPED;
          ++_stats._weight_clamp_count;
        }
      } else {
        record._flags |= LPQF_ZERO_WEIGHTS;
        ++_stats._zero_weight_count;
      }
    }

    if (!resolved) {
      // Out-of-mesh / invalid mesh fallback: nearest live probe.
      int nearest_probe = -1;
      double best_distance_squared = 1e300;
      for (int i = 0; i < static_cast<int>(_probes.size()); ++i) {
        const LightProbe &probe = _probes[i];
        if (!probe._alive) {
          continue;
        }
        double dx = position[0] - probe._position[0];
        double dy = position[1] - probe._position[1];
        double dz = position[2] - probe._position[2];
        double distance_squared = dx * dx + dy * dy + dz * dz;
        if (distance_squared < best_distance_squared) {
          best_distance_squared = distance_squared;
          nearest_probe = i;
        }
      }

      if (nearest_probe >= 0) {
        record._weight_count = 1;
        record._weights[0] = ProbeWeight(nearest_probe, 1.0f);
        record._tetra_id = -1;
        record._raw_color = _probes[nearest_probe]._color;
        record._flags |= LPQF_NEAREST_PROBE_FALLBACK;
        record._fallback_reason = LPFB_NEAREST_PROBE;
        ++_stats._nearest_probe_fallback_count;
      } else {
        record._raw_color = _fallback_color;
        record._flags |= LPQF_NO_PROBES;
        record._fallback_reason = LPFB_AMBIENT;
        ++_stats._ambient_fallback_count;
      }

      if (saw_deleted_reference) {
        record._flags |= LPQF_DELETED_REFERENCE;
        ++_stats._deleted_probe_count;
      }
      if (saw_degenerate &&
          (record._flags & LPQF_ZERO_WEIGHTS) == 0) {
        record._flags |= LPQF_ZERO_WEIGHTS;
        ++_stats._zero_weight_count;
      }
    } else if (saw_deleted_reference) {
      // The winning tetrahedron was valid, but the structure still contains
      // tetrahedra referencing deleted probes: surface the invalidation.
      record._flags |= LPQF_DELETED_REFERENCE;
      ++_stats._deleted_probe_count;
    }
  }

  // ---- Jump detection on the raw signal ----------------------------------
  const PN_stdfloat raw_luma = color_luma(record._raw_color);
  if (state._has_prev) {
    const PN_stdfloat previous_luma = color_luma(state._prev_raw);
    const PN_stdfloat jump_delta = std::fabs(raw_luma - previous_luma);
    record._jump_delta = jump_delta;
    _stats._last_jump = jump_delta;
    if (jump_delta > _stats._max_jump) {
      _stats._max_jump = jump_delta;
    }
    if (record._tetra_id != state._prev_tetra) {
      ++_stats._tetra_switch_count;
    }
    if (jump_delta > _jump_threshold) {
      ++_stats._jump_count;
    }
  }

  // ---- Temporal smoothing -------------------------------------------------
  LColor smoothed = record._raw_color;
  if (smooth_alpha > 0.0f) {
    if (!state._has_prev) {
      smoothed = record._raw_color;
    } else {
      for (int channel = 0; channel < 4; ++channel) {
        smoothed[channel] =
            state._prev_smoothed[channel] +
            smooth_alpha *
                (record._raw_color[channel] - state._prev_smoothed[channel]);
      }
    }
    record._flags |= LPQF_SMOOTHED;
  }
  record._smoothed_color = smoothed;

  if (state._has_prev) {
    const PN_stdfloat smoothed_delta =
        std::fabs(color_luma(smoothed) - color_luma(state._prev_smoothed));
    record._smoothed_jump_delta = smoothed_delta;
    if (smoothed_delta > _stats._max_smoothed_jump) {
      _stats._max_smoothed_jump = smoothed_delta;
    }
    if (smoothed_delta > _jump_threshold) {
      ++_stats._smoothed_jump_count;
    }
  }

  state._prev_raw = record._raw_color;
  state._prev_smoothed = smoothed;
  state._prev_tetra = record._tetra_id;
  state._has_prev = true;
}

void LightProbeGrid::update_queries(const PTA_LVecBase3 &positions,
                                    PN_stdfloat dt) {
  const int count = static_cast<int>(positions.size());
  ensure_table(count);
  ensure_hot();
  ++_stats._frame_count;
  const PN_stdfloat smooth_alpha = compute_smooth_alpha(dt);
  for (int i = 0; i < count; ++i) {
    const LVecBase3f &point = positions[i];
    LPoint3 position(point[0], point[1], point[2]);
    evaluate(position, i, smooth_alpha, _row_states[i], _table->row(i));
  }
}

void LightProbeGrid::update_queries(const PTA_LVecBase3 &positions,
                                    const PTA_int &object_ids,
                                    PN_stdfloat dt) {
  const int count = static_cast<int>(positions.size());
  ensure_table(count);
  ensure_hot();
  ++_stats._frame_count;
  const PN_stdfloat smooth_alpha = compute_smooth_alpha(dt);
  const bool has_ids = static_cast<int>(object_ids.size()) == count;
  for (int i = 0; i < count; ++i) {
    const LVecBase3f &point = positions[i];
    LPoint3 position(point[0], point[1], point[2]);
    const int object_id = has_ids ? object_ids[i] : i;
    evaluate(position, object_id, smooth_alpha, _row_states[i],
             _table->row(i));
  }
}

ProbeQueryRecord LightProbeGrid::query(int object_id, const LPoint3 &position,
                                       PN_stdfloat dt) {
  RowState &state = _scalar_states[object_id];
  ProbeQueryRecord record;
  ensure_hot();
  evaluate(position, object_id, compute_smooth_alpha(dt), state, record);
  return record;
}

void LightProbeGrid::output(std::ostream &out) const {
  out << "LightProbeGrid(probes=" << get_num_probes()
      << ", deleted=" << _deleted_probe_total
      << ", tetrahedra=" << get_num_tetrahedra()
      << ", structure_version=" << _structure_version
      << ", table_rows=" << ( _table != nullptr ? _table->size() : 0) << ")\n"
      << _stats.format();
}
