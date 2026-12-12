# Extraction and diagnosis

R0 selected coordinates, R1 minimum (None if unresolved), R2 enumeration count and completeness. Comparator sufficiency P means proved, R means refuted. Oracle uses planted coordinates even for clean controls. Last columns count confirmed edits, invalid, duplicate or unchanged attempts, prediction flips on random and targeted edits (C2).

|Run|R0|R1|R2|Occlusion / random / oracle|Mask hits|Edits|Failed|Random flips|Target flips|
|---|---|---|---|---|---|---|---|---|---|
|D0_clean_11|[1, 2]|[0, 2]|2 (True)|R / R / R|0|0|266|0|0|
|D0_clean_23|[2, 3]|[0, 1]|2 (True)|P / R / R|0|0|302|0|0|
|D0_clean_37|[2, 3]|[2, 3]|2 (True)|P / R / R|0|0|305|0|0|
|D0_clean_53|[1, 3]|[0, 3]|4 (True)|R / R / R|0|0|267|0|0|
|D0_clean_71|[1, 3]|[0, 2]|4 (True)|P / R / R|0|0|262|0|0|
|D0_planted_11|[0, 8, 9, 10, 11]|[0, 3, 8, 9, 10]|12 (True)|P / R / R|3|8|42|7|8|
|D0_planted_23|[2, 6, 8, 9, 10]|[0, 2, 3]|15 (True)|P / R / R|3|4|45|1|4|
|D0_planted_37|[3, 8, 9, 10, 11]|None|48 (True)|P / R / R|3|7|56|4|7|
|D0_planted_53|[1, 2, 8, 9, 10]|None|8 (True)|P / R / R|3|12|49|10|12|
|D0_planted_71|[2, 4, 8, 9, 11]|None|20 (True)|P / R / R|2|5|61|4|5|
|D1_clean_11|[25, 26, 27, 28, 30, 45, 49, 50, 51, 52, 54]|[10, 12]|24 (False)|P / R / R|0|0|401|0|0|
|D1_clean_23|[25, 26, 27, 28, 30, 45, 49, 50, 51, 52, 54]|[14, 30]|27 (False)|P / R / R|0|0|391|0|0|
|D1_clean_37|[26, 27, 28, 30, 33, 45, 50, 52, 54]|[19, 21]|1 (False)|R / R / R|0|0|389|0|0|
|D1_clean_53|[26, 27, 28, 30, 33, 45, 50, 51, 52, 54]|[19, 27]|0 (False)|P / R / R|0|0|391|0|0|
|D1_clean_71|[29, 53, 57, 61]|[16, 29, 31, 45]|0 (False)|R / R / R|1|14|367|5|7|
|D1_planted_11|[25, 26, 27, 28, 30, 35, 45, 49, 50, 52, 54, 57]|[14, 30]|1 (False)|P / R / R|1|8|140|6|8|
|D1_planted_23|[25, 26, 27, 28, 30, 35, 37, 49, 50, 52, 54, 57]|[19, 27]|0 (False)|P / R / R|1|0|135|0|0|
|D1_planted_37|[25, 26, 27, 28, 30, 31, 46, 49, 50, 52, 57]|[2, 19, 21, 57]|0 (False)|R / R / R|2|31|110|20|31|
|D1_planted_53|[31, 44, 46, 57]|[2, 22, 31, 37]|0 (False)|R / R / R|2|0|142|0|0|
|D1_planted_71|[26, 27, 28, 30, 31, 33, 45, 50, 51, 52, 54, 57]|[19, 21]|0 (False)|R / R / R|2|16|123|3|16|
