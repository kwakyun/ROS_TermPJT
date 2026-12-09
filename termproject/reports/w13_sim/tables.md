| 정책 | Jetson | ideal | occ_real | real_fit | real_fit_pan0 | real_fit_pan_hi | real_fit 3종 합 |
|---|---|---|---|---|---|---|---|
| v1_r1 | tick | 10 | 10 | 0 | 0 | 0 | **0**/30 |
| v1_r1 | tick vs0.5 | 0 | 0 | 0 | 0 | 0 | **0**/30 |
| v1_r1 | tick vs0.7 | 10 | 10 | 0 | 0 | 0 | **0**/30 |
| v1_r1 | band | 0 | 0 | 0 | 0 | 0 | **0**/30 |
| v1_r1 | band vs0.7 | 0 | 0 | 0 | 0 | 0 | **0**/30 |
| v2_r1cmd | tick | 9 | 9 | 0 | 0 | 0 | **0**/30 |
| v2_r1cmd | tick vs0.5 | 7 | 5 | 0 | 0 | 0 | **0**/30 |
| v2_r1cmd | tick vs0.7 | 10 | 9 | 0 | 1 | 0 | **1**/30 |
| v2_r1cmd | band | 0 | 0 | 6 | 3 | 0 | **9**/30 |
| v2_r1cmd | band vs0.7 | 0 | 0 | 6 | 3 | 2 | **11**/30 |
| v2b_view | tick | 9 | 8 | 0 | 1 | 1 | **2**/30 |
| v2b_view | tick vs0.5 | 6 | 5 | 0 | 0 | 0 | **0**/30 |
| v2b_view | tick vs0.7 | 9 | 8 | 0 | 1 | 0 | **1**/30 |
| v2b_view | band | 0 | 0 | 2 | 4 | 2 | **8**/30 |
| v2b_view | band vs0.7 | 0 | 0 | 7 | 4 | 2 | **13**/30 |
| p90 raw | tick | 9 | 6 | 0 | 0 | 0 | **0**/30 |
| p90 raw | tick vs0.5 | 9 | 8 | 0 | 0 | 0 | **0**/30 |
| p90 raw | tick vs0.7 | 8 | 9 | 0 | 0 | 0 | **0**/30 |
| p90 raw | band | 0 | 0 | 0 | 0 | 0 | **0**/30 |
| p90 raw | band vs0.7 | 0 | 0 | 0 | 0 | 0 | **0**/30 |
| p90 none | tick | 10 | 9 | 3 | 1 | 0 | **4**/30 |
| p90 none | tick vs0.5 | 1 | 3 | 0 | 0 | 0 | **0**/30 |
| p90 none | tick vs0.7 | 4 | 3 | 1 | 1 | 1 | **3**/30 |
| p90 none | band | 1 | 0 | 3 | 1 | 1 | **5**/30 |
| p90 none | band vs0.7 | 0 | 0 | 2 | 2 | 0 | **4**/30 |

**ideal** — 단계 도달 (파지/들어올림/내려놓음/해제/성공 | 끝 목표 안), 추종 오차 te [mrad], 주요 종료

| 정책 | Jetson | 단계 | te | 종료 |
|---|---|---|---|---|
| v1_r1 | tick | 10/10/10/10/10 \| 10 | 3.3654 | success 10 |
| v1_r1 | tick vs0.5 | 10/10/9/0/0 \| 1 | 1.7069 | timeout_carrying 8, dropped 2 |
| v1_r1 | tick vs0.7 | 10/10/10/10/10 \| 10 | 2.5835 | success 10 |
| v1_r1 | band | 0/0/0/0/0 \| 0 | 28.9981 | grasp_fail 10 |
| v1_r1 | band vs0.7 | 0/0/0/0/0 \| 0 | 25.5973 | grasp_fail 10 |
| v2_r1cmd | tick | 10/10/9/9/9 \| 10 | 3.1678 | success 9, dropped 1 |
| v2_r1cmd | tick vs0.5 | 10/8/8/7/7 \| 7 | 1.7885 | success 7, grasp_fail 2, timeout_carrying 1 |
| v2_r1cmd | tick vs0.7 | 10/10/10/10/10 \| 10 | 2.6309 | success 10 |
| v2_r1cmd | band | 5/2/0/0/0 \| 0 | 26.0705 | grasp_fail 8, dropped 2 |
| v2_r1cmd | band vs0.7 | 4/0/0/0/0 \| 0 | 22.6131 | grasp_fail 10 |
| v2b_view | tick | 10/10/9/9/9 \| 10 | 3.2144 | success 9, dropped 1 |
| v2b_view | tick vs0.5 | 10/7/7/6/6 \| 6 | 1.7214 | success 6, grasp_fail 3, timeout_carrying 1 |
| v2b_view | tick vs0.7 | 10/9/9/9/9 \| 9 | 2.4813 | success 9, grasp_fail 1 |
| v2b_view | band | 4/2/0/0/0 \| 0 | 25.6773 | grasp_fail 8, dropped 2 |
| v2b_view | band vs0.7 | 4/0/0/0/0 \| 0 | 23.0002 | grasp_fail 10 |
| p90 raw | tick | 10/10/9/9/9 \| 9 | 4.8361 | success 9, dropped 1 |
| p90 raw | tick vs0.5 | 10/10/9/9/9 \| 9 | 3.051 | success 9, timeout_carrying 1 |
| p90 raw | tick vs0.7 | 10/10/9/8/8 \| 8 | 3.8448 | success 8, timeout_not_released 1, out_of_area 1 |
| p90 raw | band | 0/0/0/0/0 \| 0 | 35.1398 | grasp_fail 10 |
| p90 raw | band vs0.7 | 2/2/0/0/0 \| 0 | 29.1531 | grasp_fail 8, dropped 2 |
| p90 none | tick | 10/10/10/10/10 \| 10 | 3.8908 | success 10 |
| p90 none | tick vs0.5 | 10/10/2/2/1 \| 2 | 2.4958 | timeout_carrying 8, dropped 1, success 1 |
| p90 none | tick vs0.7 | 10/10/5/5/4 \| 7 | 2.9936 | timeout_carrying 5, success 4, outside_goal 1 |
| p90 none | band | 8/8/2/1/1 \| 1 | 25.1594 | dropped 5, grasp_fail 2, timeout_carrying 2, success 1 |
| p90 none | band vs0.7 | 6/6/1/0/0 \| 0 | 24.4412 | dropped 5, grasp_fail 4, timeout_carrying 1 |

**occ_real** — 단계 도달 (파지/들어올림/내려놓음/해제/성공 | 끝 목표 안), 추종 오차 te [mrad], 주요 종료

| 정책 | Jetson | 단계 | te | 종료 |
|---|---|---|---|---|
| v1_r1 | tick | 10/10/10/10/10 \| 10 | 3.3146 | success 10 |
| v1_r1 | tick vs0.5 | 10/10/9/0/0 \| 5 | 1.5828 | timeout_carrying 7, dropped 3 |
| v1_r1 | tick vs0.7 | 10/10/10/10/10 \| 10 | 2.5521 | success 10 |
| v1_r1 | band | 0/0/0/0/0 \| 0 | 29.7816 | grasp_fail 10 |
| v1_r1 | band vs0.7 | 0/0/0/0/0 \| 0 | 25.5501 | grasp_fail 10 |
| v2_r1cmd | tick | 10/10/10/10/9 \| 9 | 3.1822 | success 9, outside_goal 1 |
| v2_r1cmd | tick vs0.5 | 10/8/6/6/5 \| 6 | 1.7156 | success 5, timeout_carrying 2, grasp_fail 2, outside_goal 1 |
| v2_r1cmd | tick vs0.7 | 10/10/10/10/9 \| 9 | 2.5382 | success 9, outside_goal 1 |
| v2_r1cmd | band | 3/2/0/0/0 \| 1 | 25.1048 | grasp_fail 8, dropped 2 |
| v2_r1cmd | band vs0.7 | 4/1/0/0/0 \| 0 | 22.5544 | grasp_fail 9, dropped 1 |
| v2b_view | tick | 10/10/10/10/8 \| 8 | 3.089 | success 8, outside_goal 2 |
| v2b_view | tick vs0.5 | 10/7/7/7/5 \| 5 | 1.718 | success 5, grasp_fail 3, outside_goal 1, timeout_carrying 1 |
| v2b_view | tick vs0.7 | 10/10/10/9/8 \| 8 | 2.3892 | success 8, timeout_not_released 1, outside_goal 1 |
| v2b_view | band | 7/1/0/0/0 \| 1 | 27.1795 | grasp_fail 9, dropped 1 |
| v2b_view | band vs0.7 | 3/0/0/0/0 \| 0 | 22.6047 | grasp_fail 10 |
| p90 raw | tick | 10/10/8/8/6 \| 7 | 4.1338 | success 6, outside_goal 2, dropped 1, timeout_carrying 1 |
| p90 raw | tick vs0.5 | 10/9/9/9/8 \| 8 | 2.9784 | success 8, timeout_carrying 1, grasp_fail 1 |
| p90 raw | tick vs0.7 | 10/9/9/9/9 \| 9 | 3.7789 | success 9, out_of_area 1 |
| p90 raw | band | 0/0/0/0/0 \| 0 | 34.5739 | grasp_fail 10 |
| p90 raw | band vs0.7 | 2/1/0/0/0 \| 0 | 28.9711 | grasp_fail 9, out_of_area 1 |
| p90 none | tick | 10/10/10/10/9 \| 10 | 4.7215 | success 9, dropped 1 |
| p90 none | tick vs0.5 | 10/10/5/5/3 \| 5 | 2.6095 | timeout_carrying 5, success 3, dropped 1, outside_goal 1 |
| p90 none | tick vs0.7 | 10/10/3/3/3 \| 7 | 3.167 | dropped 4, success 3, timeout_carrying 3 |
| p90 none | band | 8/8/1/1/0 \| 3 | 24.8391 | dropped 8, grasp_fail 2 |
| p90 none | band vs0.7 | 6/6/0/0/0 \| 1 | 24.725 | dropped 6, grasp_fail 4 |

**real_fit** — 단계 도달 (파지/들어올림/내려놓음/해제/성공 | 끝 목표 안), 추종 오차 te [mrad], 주요 종료

| 정책 | Jetson | 단계 | te | 종료 |
|---|---|---|---|---|
| v1_r1 | tick | 0/0/0/0/0 \| 0 | 10.801 | grasp_fail 10 |
| v1_r1 | tick vs0.5 | 0/0/0/0/0 \| 0 | 10.3468 | grasp_fail 10 |
| v1_r1 | tick vs0.7 | 0/0/0/0/0 \| 0 | 10.6314 | grasp_fail 10 |
| v1_r1 | band | 9/9/4/0/0 \| 0 | 9.3964 | timeout_carrying 7, dropped 2, grasp_fail 1 |
| v1_r1 | band vs0.7 | 10/10/5/0/0 \| 0 | 6.8943 | timeout_carrying 9, timeout_not_released 1 |
| v2_r1cmd | tick | 8/3/2/1/0 \| 2 | 24.1166 | grasp_fail 5, timeout_carrying 2, lift_fail 2, outside_goal 1 |
| v2_r1cmd | tick vs0.5 | 3/1/1/0/0 \| 0 | 16.4888 | grasp_fail 8, lift_fail 1, timeout_not_released 1 |
| v2_r1cmd | tick vs0.7 | 4/3/1/0/0 \| 0 | 20.4411 | grasp_fail 7, timeout_carrying 3 |
| v2_r1cmd | band | 10/10/7/7/6 \| 6 | 11.0522 | success 6, timeout_carrying 3, outside_goal 1 |
| v2_r1cmd | band vs0.7 | 10/9/7/6/6 \| 6 | 8.1522 | success 6, timeout_carrying 3, grasp_fail 1 |
| v2b_view | tick | 9/5/3/0/0 \| 0 | 24.3867 | grasp_fail 3, timeout_carrying 3, timeout_not_released 2, lift_fail 2 |
| v2b_view | tick vs0.5 | 2/1/1/0/0 \| 0 | 16.542 | grasp_fail 9, timeout_carrying 1 |
| v2b_view | tick vs0.7 | 4/3/2/0/0 \| 0 | 19.9865 | grasp_fail 6, timeout_not_released 2, lift_fail 1, timeout_carrying 1 |
| v2b_view | band | 10/10/3/3/2 \| 3 | 10.747 | timeout_carrying 6, success 2, dropped 1, outside_goal 1 |
| v2b_view | band vs0.7 | 10/10/7/7/7 \| 7 | 8.0092 | success 7, timeout_carrying 3 |
| p90 raw | tick | 0/0/0/0/0 \| 0 | 13.0651 | grasp_fail 10 |
| p90 raw | tick vs0.5 | 1/0/0/0/0 \| 0 | 13.47 | grasp_fail 10 |
| p90 raw | tick vs0.7 | 0/0/0/0/0 \| 0 | 12.8014 | grasp_fail 10 |
| p90 raw | band | 10/8/5/1/0 \| 0 | 15.644 | timeout_carrying 6, grasp_fail 2, outside_goal 1, dropped 1 |
| p90 raw | band vs0.7 | 9/8/7/4/0 \| 0 | 12.1447 | timeout_carrying 6, grasp_fail 2, outside_goal 2 |
| p90 none | tick | 10/10/9/9/3 \| 6 | 29.2905 | outside_goal 4, success 3, dropped 2, timeout_not_released 1 |
| p90 none | tick vs0.5 | 10/9/9/9/0 \| 1 | 26.9002 | outside_goal 5, timeout_carrying 2, dropped 2, grasp_fail 1 |
| p90 none | tick vs0.7 | 10/10/7/7/1 \| 5 | 26.7277 | outside_goal 3, timeout_carrying 3, lift_fail 2, dropped 1, success 1 |
| p90 none | band | 10/10/10/10/3 \| 4 | 16.5454 | outside_goal 4, success 3, timeout_carrying 2, timeout_not_released 1 |
| p90 none | band vs0.7 | 10/10/10/10/2 \| 4 | 14.6508 | outside_goal 5, success 2, timeout_not_released 1, timeout_carrying 1, dropped 1 |

**real_fit_pan0** — 단계 도달 (파지/들어올림/내려놓음/해제/성공 | 끝 목표 안), 추종 오차 te [mrad], 주요 종료

| 정책 | Jetson | 단계 | te | 종료 |
|---|---|---|---|---|
| v1_r1 | tick | 0/0/0/0/0 \| 0 | 9.7172 | grasp_fail 10 |
| v1_r1 | tick vs0.5 | 0/0/0/0/0 \| 0 | 9.0634 | grasp_fail 10 |
| v1_r1 | tick vs0.7 | 0/0/0/0/0 \| 0 | 9.4901 | grasp_fail 10 |
| v1_r1 | band | 7/4/3/1/0 \| 0 | 8.6098 | grasp_fail 6, timeout_carrying 2, out_of_area 1, outside_goal 1 |
| v1_r1 | band vs0.7 | 9/6/5/0/0 \| 0 | 5.9297 | timeout_carrying 5, grasp_fail 3, dropped 1, lift_fail 1 |
| v2_r1cmd | tick | 9/5/3/0/0 \| 0 | 23.3515 | grasp_fail 4, timeout_carrying 3, timeout_not_released 2, lift_fail 1 |
| v2_r1cmd | tick vs0.5 | 5/1/1/0/0 \| 0 | 15.9568 | grasp_fail 9, timeout_carrying 1 |
| v2_r1cmd | tick vs0.7 | 6/5/2/1/1 \| 1 | 19.8329 | grasp_fail 5, timeout_carrying 3, timeout_not_released 1, success 1 |
| v2_r1cmd | band | 10/9/5/4/3 \| 4 | 10.1088 | dropped 3, success 3, timeout_carrying 2, outside_goal 1, grasp_fail 1 |
| v2_r1cmd | band vs0.7 | 9/8/5/4/3 \| 3 | 8.0655 | timeout_carrying 4, success 3, grasp_fail 2, outside_goal 1 |
| v2b_view | tick | 10/4/4/1/1 \| 2 | 23.0143 | grasp_fail 5, timeout_carrying 2, lift_fail 1, success 1, timeout_not_released 1 |
| v2b_view | tick vs0.5 | 4/2/2/0/0 \| 0 | 16.1757 | grasp_fail 8, timeout_not_released 2 |
| v2b_view | tick vs0.7 | 6/2/1/1/1 \| 2 | 19.8237 | grasp_fail 7, lift_fail 1, success 1, timeout_carrying 1 |
| v2b_view | band | 10/10/5/5/4 \| 4 | 11.0921 | timeout_carrying 5, success 4, outside_goal 1 |
| v2b_view | band vs0.7 | 10/7/6/6/4 \| 4 | 7.6778 | success 4, grasp_fail 3, outside_goal 2, timeout_carrying 1 |
| p90 raw | tick | 4/0/0/0/0 \| 0 | 12.42 | grasp_fail 10 |
| p90 raw | tick vs0.5 | 7/0/0/0/0 \| 0 | 14.8693 | grasp_fail 9, lift_fail 1 |
| p90 raw | tick vs0.7 | 4/0/0/0/0 \| 0 | 12.3793 | grasp_fail 8, lift_fail 2 |
| p90 raw | band | 9/8/6/2/0 \| 0 | 14.4282 | timeout_carrying 5, outside_goal 2, grasp_fail 2, dropped 1 |
| p90 raw | band vs0.7 | 10/9/7/2/0 \| 0 | 12.0109 | timeout_carrying 3, outside_goal 2, timeout_not_released 2, dropped 2, grasp_fail 1 |
| p90 none | tick | 10/10/9/9/1 \| 3 | 28.3968 | outside_goal 5, dropped 3, success 1, timeout_carrying 1 |
| p90 none | tick vs0.5 | 10/10/10/10/0 \| 2 | 25.2093 | outside_goal 6, dropped 2, timeout_carrying 1, timeout_not_released 1 |
| p90 none | tick vs0.7 | 10/10/10/10/1 \| 3 | 26.7796 | outside_goal 7, dropped 2, success 1 |
| p90 none | band | 10/10/10/10/1 \| 4 | 16.7867 | outside_goal 4, timeout_carrying 3, dropped 2, success 1 |
| p90 none | band vs0.7 | 10/10/10/10/2 \| 4 | 13.1483 | outside_goal 4, success 2, timeout_not_released 2, timeout_carrying 1, dropped 1 |

**real_fit_pan_hi** — 단계 도달 (파지/들어올림/내려놓음/해제/성공 | 끝 목표 안), 추종 오차 te [mrad], 주요 종료

| 정책 | Jetson | 단계 | te | 종료 |
|---|---|---|---|---|
| v1_r1 | tick | 0/0/0/0/0 \| 0 | 12.347 | grasp_fail 10 |
| v1_r1 | tick vs0.5 | 0/0/0/0/0 \| 0 | 11.4767 | grasp_fail 10 |
| v1_r1 | tick vs0.7 | 0/0/0/0/0 \| 0 | 12.2824 | grasp_fail 10 |
| v1_r1 | band | 10/10/4/0/0 \| 1 | 10.4447 | timeout_carrying 9, dropped 1 |
| v1_r1 | band vs0.7 | 10/5/3/0/0 \| 0 | 7.4766 | timeout_carrying 4, grasp_fail 4, timeout_not_released 1, lift_fail 1 |
| v2_r1cmd | tick | 8/5/3/0/0 \| 0 | 24.9473 | grasp_fail 3, timeout_carrying 3, timeout_not_released 2, lift_fail 2 |
| v2_r1cmd | tick vs0.5 | 3/0/0/0/0 \| 0 | 17.4805 | grasp_fail 8, lift_fail 2 |
| v2_r1cmd | tick vs0.7 | 7/1/0/0/0 \| 1 | 20.9766 | grasp_fail 9, timeout_carrying 1 |
| v2_r1cmd | band | 10/10/0/0/0 \| 0 | 12.0073 | timeout_carrying 9, dropped 1 |
| v2_r1cmd | band vs0.7 | 10/10/2/2/2 \| 2 | 9.8737 | timeout_carrying 8, success 2 |
| v2b_view | tick | 8/5/3/1/1 \| 4 | 26.0168 | grasp_fail 5, timeout_carrying 4, success 1 |
| v2b_view | tick vs0.5 | 3/1/0/0/0 \| 0 | 17.6004 | grasp_fail 8, lift_fail 1, timeout_carrying 1 |
| v2b_view | tick vs0.7 | 5/2/1/0/0 \| 1 | 20.9548 | grasp_fail 8, timeout_carrying 1, timeout_not_released 1 |
| v2b_view | band | 10/10/2/2/2 \| 3 | 12.0301 | timeout_carrying 8, success 2 |
| v2b_view | band vs0.7 | 10/10/2/2/2 \| 2 | 9.8963 | timeout_carrying 8, success 2 |
| p90 raw | tick | 0/0/0/0/0 \| 0 | 13.8916 | grasp_fail 10 |
| p90 raw | tick vs0.5 | 1/0/0/0/0 \| 0 | 13.3986 | grasp_fail 9, lift_fail 1 |
| p90 raw | tick vs0.7 | 1/0/0/0/0 \| 0 | 13.7599 | grasp_fail 9, lift_fail 1 |
| p90 raw | band | 10/9/6/2/0 \| 0 | 14.765 | timeout_carrying 5, dropped 2, outside_goal 2, grasp_fail 1 |
| p90 raw | band vs0.7 | 10/9/4/3/0 \| 0 | 13.7995 | timeout_carrying 3, outside_goal 3, dropped 2, out_of_area 1, grasp_fail 1 |
| p90 none | tick | 10/10/10/10/0 \| 3 | 30.2585 | outside_goal 5, dropped 3, lift_fail 1, timeout_not_released 1 |
| p90 none | tick vs0.5 | 9/9/8/8/0 \| 2 | 29.4536 | outside_goal 5, timeout_carrying 3, dropped 1, grasp_fail 1 |
| p90 none | tick vs0.7 | 10/10/9/8/1 \| 5 | 27.8424 | timeout_not_released 3, timeout_carrying 2, outside_goal 2, dropped 1, out_of_area 1, success 1 |
| p90 none | band | 10/10/10/10/1 \| 3 | 18.4599 | outside_goal 5, timeout_carrying 4, success 1 |
| p90 none | band vs0.7 | 10/10/10/9/0 \| 2 | 17.6596 | dropped 3, outside_goal 3, timeout_carrying 2, timeout_not_released 1, out_of_area 1 |
