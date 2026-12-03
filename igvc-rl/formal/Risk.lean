import Mathlib

namespace IGVC

theorem edge_cost_lower (w r : ℝ) (hw : 0 ≤ w) (hr : 0 ≤ r) :
    1 ≤ 1 + w * r := by
  have h := mul_nonneg hw hr
  linarith

theorem risk_score_monotone (m w a b : ℝ) (hw : 0 ≤ w) (hab : a ≤ b) :
    m + w * a ≤ m + w * b := by
  exact add_le_add_left (mul_le_mul_of_nonneg_left hab hw) m

end IGVC
