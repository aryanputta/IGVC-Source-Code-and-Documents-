import Mathlib

namespace IGVC

def occupancyUpdate (prior evidence base limit : ℝ) : ℝ :=
  max (-limit) (min limit (prior + evidence - base))

theorem occupancy_lower (prior evidence base limit : ℝ) :
    -limit ≤ occupancyUpdate prior evidence base limit := by
  exact le_max_left _ _

theorem occupancy_upper (prior evidence base limit : ℝ) (h : 0 ≤ limit) :
    occupancyUpdate prior evidence base limit ≤ limit := by
  unfold occupancyUpdate
  exact max_le (by linarith) (min_le_left _ _)

theorem occupancy_monotone (prior e1 e2 base limit : ℝ) (h : e1 ≤ e2) :
    occupancyUpdate prior e1 base limit ≤ occupancyUpdate prior e2 base limit := by
  unfold occupancyUpdate
  exact max_le_max le_rfl (min_le_min le_rfl (by linarith))

end IGVC
