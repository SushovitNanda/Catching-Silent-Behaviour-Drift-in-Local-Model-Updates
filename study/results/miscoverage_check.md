# Follow-up on interval miscoverage (2026-12-07, not in the frozen plan)
The main replay (200 orders per pair) gave 5.5 % any-set miscoverage for gemma Q4_K_M (11 of 200; limit 5 %; chance of 11 or more at a true 5 %: 0.42).
Same test with 10,000 new orders for the four highest pairs: gemma Q4_K_M 3.49 %, gemma Q3_K_M 3.58 %, gemma Q5_K_M 2.96 %, llama Q2_K 2.43 %.
The main result stays the 200-order run; this is reported next to it. Script: study/check_miscoverage.py (run from repo/).
