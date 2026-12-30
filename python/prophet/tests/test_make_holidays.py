# Copyright (c) Facebook, Inc. and its affiliates.

# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import pandas as pd
import pytest

from prophet.make_holidays import make_holidays_df


class TestMakeHolidaysDf:
    def test_state_selects_subdivision_like_province(self):
        national = make_holidays_df([2024], "US")
        by_province = make_holidays_df([2024], "US", province="CA")
        by_state = make_holidays_df([2024], "US", state="CA")
        assert not by_province.equals(national)
        pd.testing.assert_frame_equal(by_state, by_province)

    def test_same_subdivision_as_province_and_state(self):
        by_province = make_holidays_df([2024], "AU", province="NSW")
        by_both = make_holidays_df([2024], "AU", province="NSW", state="NSW")
        pd.testing.assert_frame_equal(by_both, by_province)

    def test_conflicting_province_and_state(self):
        with pytest.raises(ValueError, match="province"):
            make_holidays_df([2024], "US", province="CA", state="NY")
