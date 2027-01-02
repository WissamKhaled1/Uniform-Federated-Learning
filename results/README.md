Put the unzipped result folders here. All four are finished:

| Folder | Runs | Contents |
| --- | --- | --- |
| `session_A` | 1,010 | E0, E1, E2, E3 and the first version of E5 |
| `session_B` | 462 | E6 and E11 |
| `session_C` | 808 | E4, E7, E8, E9 and E10 |
| `session_custom` | 320 | E5 with a learning rate of 0.1, and E7 with more tuning values |
| `pilot` | 1,136 | The first version of the study (seeds 1 to 6, size ratio 4) |

**Which runs count:** the E5 runs in `session_A`, and the FedAdam and FedLC runs that used the old tuning values,
were replaced by `session_custom`. The code picks the right ones by itself. Do not average the files by hand.

The pilot was used to improve the design. The code never reads it, so do not move it out of `pilot`.
