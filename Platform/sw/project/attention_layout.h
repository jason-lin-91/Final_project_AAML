#ifndef PLATFORM_SW_PROJECT_ATTENTION_LAYOUT_H_
#define PLATFORM_SW_PROJECT_ATTENTION_LAYOUT_H_

#include <cstdint>
namespace attention {
// Single-interpreter pipeline. The resolver checks the model, mask, LUT
// readiness and probability zero point (-128) before choosing this path.
void layout_scores(int layer, const int8_t* scores);  // input [8,125,125]
// On failure the scratch buffer is incomplete. Abort this invocation
// without calling layout_finish or retrying with the overwritten weights.
bool layout_context(const int8_t* v, int v_zero, int out_zero,
                    int32_t multiplier, int shift);  // V [125,512]
void layout_finish(int8_t* output);  // merged context [125,512]
int layout_shared_heads();
#if ATTENTION_QK
struct ScorePlan {
  int q_zero, k_zero, out_zero, shift;
  int32_t multiplier;
  int radius;
  int8_t probability;
  bool ready;
};
bool layout_score_plan(int layer, ScorePlan& plan);
enum class ScoreResult { Original, Computed, Error };
ScoreResult layout_bounded(int layer, const ScorePlan& plan,
                           const int8_t* q, const int8_t* k);
#if ATTENTION_AUDIT
const int8_t* layout_raw_score(int h, int r);
int layout_radius();
#endif
#endif
#if ATTENTION_AUDIT
// Snapshot valid between layout_scores and layout_context only.
const int8_t* layout_weights(int head, int row);
#endif
}  // namespace attention

#endif
