# Individually Reviewed Periodic Validation Pool

All 95 original preview images and 68 seeded supplemental validation candidates were inspected individually using the full scene, source geometry, and rectified plate crops. Model predictions and scores were not used to select cases. Supplemental candidates come only from the existing project validation holdout (seed 20261114).

The frozen pool contains 105 images, 138 plates, 132 OCR-eligible plates, and 26 multi-plate images. Blur, night scenes, obliqueness, color cast, and glare are retained. Unverifiable full transcripts are masked only for OCR; their detection targets remain. Images with visible missing annotations, misplaced geometry, or uncertain scene completeness are excluded. No missing plates were silently treated as background.

This is a manually reviewed diagnostic pool, not a representative benchmark. Coverage means visible plate regions under visual inspection; fully occluded/off-image plates do not count. Very small ambiguous regions can still escape inspection. Multiple views of the same vehicle may occur within validation, so images are not statistically independent. Training and test plate identities remain disjoint. Original source split names in image IDs do not replace the project holdout membership check.

The manifest and identifying review cards remain in ignored local data directories. Its SHA256 and aggregate counts are in summary.json. New TensorBoard scalars use `validation_reviewed/`; old `validation/` curves remain historical and must not be joined. Changing the pool also resets best-checkpoint selection and threshold calibration.

| Case | Source | Decision | Visual finding |
| --- | --- | --- | --- |
| P000 | crpd_multi | exclude | missing_plates |
| P001 | crpd_multi | accept | All three visible plates localized and transcriptions checked; original and brightness-enhanced full scene inspected. Blue roof sign is not a plate; foreground hatchback plate lies outside frame. Night case retained. |
| P002 | crpd_multi | exclude | missing_plates |
| P003 | crpd_multi | exclude | missing_plates |
| P004 | crpd_multi | accept | Three visible plate instances and all strings checked. Foreground taxi roof has no visible plate in frame. |
| P005 | crpd_multi | exclude | missing_plates |
| P006 | crpd_multi | exclude | missing_plates |
| P007 | crpd_multi | exclude | uncertain_completeness |
| P008 | crpd_multi | exclude | missing_plates |
| P009 | crpd_multi | accept | All four visible plates localized and strings checked; full scene and exposure-enhanced view inspected. Night/glare case retained. |
| P010 | crpd_multi | exclude | missing_plates |
| P011 | crpd_multi | exclude | missing_plates |
| P012 | crpd_multi | exclude | uncertain_border_plate |
| P013 | crpd_multi | exclude | missing_plates |
| P014 | crpd_multi | exclude | missing_plates |
| P015 | crpd_multi | exclude | missing_plates |
| P016 | crpd_multi | exclude | missing_plates |
| P017 | crpd_multi | exclude | missing_plates |
| P018 | crpd_multi | accept | All three visible plates and strings checked. Original-resolution upper crop confirms the following car's plate is fully occluded by the foreground sedan. |
| P019 | crpd_double | accept | Two visible plates correctly localized; both strings checked despite mild blur. Foreground partial vehicle has no plate visible in frame. |
| P020 | crpd_double | exclude | missing_plates |
| P021 | crpd_double | exclude | missing_plates |
| P022 | crpd_double | exclude | missing_plates |
| P023 | crpd_double | exclude | missing_plates |
| P024 | crpd_double | accept | Both visible plates and full strings checked; no additional plate candidates in the full road scene. |
| P025 | crpd_double | accept | Both visible plates and strings checked, including oblique right-hand vehicle. No other visible plates. |
| P026 | crpd_double | accept | Two rear plates and strings checked in the night scene. Foreground vehicle is truncated above its plate. |
| P027 | crpd_double | accept | Both visible plates localized and strings checked, including the smaller distant plate; mild blur retained. |
| P028 | crpd_double | exclude | uncertain_occluded_plate |
| P029 | crpd_double | accept | Truck and partially occluded upper white car are the only visible plate instances; both full strings checked. |
| P030 | crpd_double | accept | Both car plates and full strings checked. Foreground partial car has no plate visible; motorcycle faces the camera with no visible plate. |
| P031 | crpd_double | exclude | missing_plates |
| P032 | crpd_double | exclude | missing_plates |
| P033 | crpd_double | accept | Two visible plates and strings checked. Red foreground car is truncated above its plate. |
| P034 | crpd_double | exclude | missing_plates |
| P035 | crpd_double | exclude | uncertain_border_plate |
| P036 | crpd_double | exclude | missing_plates |
| P037 | crpd_double | accept | Both visible car plates and full strings checked; night glare and smaller background target retained. |
| P038 | ccpd_base | exclude | missing_plates |
| P039 | ccpd_base | accept | One visible plate, all characters checked. Other vehicle fragments contain no visible plate; green color cast retained. |
| P040 | ccpd_base | accept | Single rear plate with all characters checked; no additional visible plates in the full image. |
| P041 | ccpd_base | accept | Single close oblique front plate; polygon and all characters checked. |
| P042 | ccpd_base | accept | Single close rear plate; polygon and full string checked. |
| P043 | ccpd_base | exclude | uncertain_completeness |
| P044 | ccpd_base | accept | Single visible rear plate and full string checked; no other discernible plate instances in the full scene. |
| P045 | ccpd_base | accept | Single visible rear plate, including Shanghai prefix and full suffix, checked against the crop. |
| P046 | ccpd_base | accept | Single visible rear plate and string checked. Foreground white vehicle fragment has no visible plate. |
| P047 | ccpd_base | accept | Single close front plate and all characters checked; no other plate-bearing vehicle region in frame. |
| P048 | ccpd_base | accept | Single close oblique front plate; all characters and polygon checked. |
| P049 | ccpd_base | accept | Single front plate with all characters checked; no other visible plate regions. |
| P050 | ccpd_base | accept | Single close rear plate and full string checked; foreground vehicle fragment has no visible plate. |
| P051 | ccpd_base | accept | Single discernible rear plate with the Q prefix and full suffix checked. Other vehicle fragments do not expose a plate. |
| P052 | ccpd_base | accept | Single close front plate, polygon and full string checked. |
| P053 | ccpd_base | accept | Single rear plate and full string checked despite color cast; numbered parking marker on ground is not a plate. |
| P054 | ccpd_base | accept | Single visible front plate and string checked; low contrast/color cast retained. |
| P055 | ccpd_base | accept | Single visible front plate and full string checked; dark night case retained. |
| P056 | ccpd_base | exclude | missing_plates |
| P057 | ccpd_green | accept | Single visible green rear plate, polygon and all eight characters checked; glare/low contrast retained. |
| P058 | ccpd_green | accept | Single close green front plate; all eight characters and polygon checked. |
| P059 | ccpd_green | accept | Single oblique green rear plate; all eight characters checked despite image noise and low light. |
| P060 | ccpd_green | exclude | uncertain_completeness |
| P061 | ccpd_green | accept | Single close green rear plate; all eight characters and polygon checked. |
| P062 | ccpd_green | accept | Single visible green rear plate; all eight characters checked; vehicle fragments have no other exposed plate. |
| P063 | ccpd_green | accept | Single visible Tesla front plate, full string checked. Foreground white vehicle is truncated outside its plate location. |
| P064 | ccpd_green | accept | Single green rear plate and full string checked. Printed service/QR markings on the body are not plates. |
| P065 | ccpd_green | accept | Single green front plate and all characters checked; foreground red vehicle fragment has no plate visible. |
| P066 | ccpd_green | accept | Single visible green front plate and all characters checked. |
| P067 | ccpd_green | exclude | missing_plates |
| P068 | ccpd_green | accept | Close rear red Chery; complete single plate. |
| P069 | ccpd_green | accept | Oblique dark sedan front; complete eight-character plate. |
| P070 | ccpd_green | accept | Silver rear vehicle; complete eight-character plate. |
| P071 | ccpd_green | accept | White JAC rear; service advertising is not a plate. |
| P072 | ccpd_green | accept | Close JAC front; complete oblique plate. |
| P073 | ccpd_green | accept | Close Baojun front; complete plate. |
| P074 | ccpd_green | accept | Geely rear; background contains no discernible additional plate. |
| P075 | ccpd_green | accept | BAIC rear; background fragments show no additional plate. |
| P076 | ccpd_robustness | accept | Blurred Jeep front retained; transcript remains visually consistent. |
| P077 | ccpd_robustness | accept | Blurred white sedan front retained; transcript visually consistent. |
| P078 | ccpd_robustness | exclude | Cannot certify completeness of distant vehicles at upper edge. |
| P079 | ccpd_robustness | accept | Oblique VW rear with green cast; complete plate. |
| P080 | ccpd_robustness | accept | Jaguar rear; motorcycle front has no visible plate. |
| P081 | ccpd_robustness | accept | Noisy Nissan rear retained; complete plate. |
| P082 | ccpd_robustness | accept | Night SUV rear with glare; detection complete but full transcript cannot be independently certified. |
| P083 | ccpd_robustness | accept | Oblique white Ford front; complete plate. |
| P084 | ccpd_robustness | accept | Blurred Nissan front retained; transcript legible. |
| P085 | ccpd_robustness | accept | Oblique VW rear; complete plate. |
| P086 | ccpd_robustness | accept | Night rear vehicle retained; glare makes full transcript uncertain. |
| P087 | ccpd_robustness | accept | Close Audi front; motorcycle mirror is not a plate. |
| P088 | ccpd_robustness | accept | Oblique Kia front; complete plate. |
| P089 | ccpd_robustness | exclude | Additional distant vehicles have visible unannotated plates. |
| P090 | ccpd_robustness | accept | Low-exposure Kia rear retained; transcript consistent. |
| P091 | ccpd_robustness | exclude | Cannot certify completeness of partially visible background vehicles. |
| P092 | ccpd_robustness | accept | Overexposed Audi rear retained; full transcript cannot be certified. |
| P093 | ccpd_robustness | accept | Oblique Honda front retained; transcript consistent. |
| P094 | ccpd_robustness | accept | Dark night front retained; full transcript cannot be certified. |
| S000 | crpd_multi | exclude | Unannotated left white car front plate. |
| S001 | crpd_multi | exclude | Unannotated upper center black car rear plate. |
| S002 | crpd_multi | exclude | Numerous unannotated traffic plates. |
| S003 | crpd_multi | accept | Three plates; foreground bus plate is outside the image. |
| S004 | crpd_multi | exclude | Unannotated upper white sedan rear plate. |
| S005 | crpd_multi | exclude | Unannotated right and upper vehicle plates. |
| S006 | crpd_multi | exclude | Unannotated upper right sedan front plate. |
| S007 | crpd_multi | exclude | Unannotated upper left taxi front plate. |
| S008 | crpd_multi | exclude | Unannotated left van and upper vehicle plates. |
| S009 | crpd_multi | exclude | Cannot certify plate coverage of top-border night vehicles. |
| S010 | crpd_multi | accept | Three front plates; upper border truncation retains labeled plates. |
| S011 | crpd_multi | exclude | Unannotated small front plate near upper center edge. |
| S012 | crpd_multi | exclude | Many unannotated traffic and parked-car plates. |
| S013 | crpd_multi | exclude | Unannotated top red car and left car plates. |
| S014 | crpd_multi | exclude | Unannotated intersection traffic plates. |
| S015 | crpd_multi | exclude | Unannotated central foreground sedan rear plate. |
| S016 | crpd_double | exclude | Unannotated upper right dark vehicle front plate. |
| S017 | crpd_double | accept | Two complete front plates; other vehicle fragments have no visible plate. |
| S018 | crpd_double | accept | Two isolated front plates. |
| S019 | crpd_double | accept | Two night front plates; right-edge vehicle plate is outside the frame. |
| S020 | crpd_double | accept | Sedan and yellow truck plate; complete scene. |
| S021 | crpd_double | accept | Two isolated front plates. |
| S022 | crpd_double | accept | Mercedes and van plates; complete scene. |
| S023 | crpd_double | exclude | Unannotated top-border night vehicle plates. |
| S024 | crpd_double | accept | Two isolated front plates. |
| S025 | crpd_double | exclude | Unannotated left parked vehicle plates. |
| S026 | crpd_double | accept | Two front plates; top-border plate is labeled. |
| S027 | crpd_double | exclude | Unannotated taxi rear plate and upper edge plate. |
| S028 | crpd_double | exclude | Unannotated background BMW front plate. |
| S029 | crpd_double | accept | Yellow van plate and SUV plate; complete scene. |
| S030 | crpd_double | accept | Two isolated front plates. |
| S031 | crpd_double | accept | Two night front plates, glare retained. |
| S032 | ccpd_base | accept | Close Honda front; foreground tail fragment has no plate. |
| S033 | ccpd_base | exclude | Unannotated background traffic plates. |
| S034 | ccpd_base | exclude | Unannotated upper left dark vehicle front plate. |
| S035 | ccpd_base | accept | Honda rear; complete plate. |
| S036 | ccpd_base | exclude | Cannot certify completeness of distant top-right vehicle. |
| S037 | ccpd_base | exclude | Cannot certify plate coverage of background parked vehicles. |
| S038 | ccpd_base | exclude | Unannotated upper left white vehicle rear plate. |
| S039 | ccpd_base | accept | Close Hyundai front; complete plate. |
| S040 | ccpd_base | accept | Noisy Honda rear retained. |
| S041 | ccpd_base | accept | Close SUV rear; complete plate. |
| S042 | ccpd_base | accept | Oblique VW front; red tail fragment has no plate. |
| S043 | ccpd_base | accept | Night VW rear retained; transcript legible. |
| S044 | ccpd_green | accept | Close red Changan front; complete green plate. |
| S045 | ccpd_green | accept | Close JAC front; complete green plate. |
| S046 | ccpd_green | accept | Geely rear; complete green plate. |
| S047 | ccpd_green | accept | Close JAC rear; complete green plate. |
| S048 | ccpd_green | accept | Close BYD front; complete green plate. |
| S049 | ccpd_green | accept | Tesla front; complete green plate. |
| S050 | ccpd_green | accept | Close Changan rear; complete green plate. |
| S051 | ccpd_green | accept | JAC front; upper edge fragment shows no additional plate. |
| S052 | ccpd_green | accept | Oblique JAC front; complete green plate. |
| S053 | ccpd_green | accept | Geely front; complete green plate. |
| S054 | ccpd_green | accept | Blurred night JAC front retained; transcript consistent. |
| S055 | ccpd_green | accept | BAIC rear; complete green plate. |
| S056 | ccpd_robustness | accept | Dark close rear retained; transcript consistent. |
| S057 | ccpd_robustness | accept | Close VW front; complete plate. |
| S058 | ccpd_robustness | accept | Blurred BMW rear retained; transcript consistent. |
| S059 | ccpd_robustness | accept | Motion-blurred Chevrolet front retained. |
| S060 | ccpd_robustness | accept | Highly oblique BMW front retained. |
| S061 | ccpd_robustness | accept | Oblique Landwind front retained. |
| S062 | ccpd_robustness | accept | Overexposed Chevrolet front; geometry complete but transcript cannot be certified. |
| S063 | ccpd_robustness | accept | Oblique noisy Wuling front retained. |
| S064 | ccpd_robustness | exclude | Source quadrilateral is on a road sign, not the target vehicle plate; target plate unannotated. |
| S065 | ccpd_robustness | accept | Oblique Haval front retained. |
| S066 | ccpd_robustness | accept | Blurred VW rear retained; adjacent car plate is occluded/outside view. |
| S067 | ccpd_robustness | accept | Blurred Honda front retained. |

## Checkpoint transition

The next complete atomic checkpoint was step 4000. Training was stopped after that save and resumed from step 4000 with model, optimizer, step, and RNG state restored. Data workers start a new shuffled iterator. Batch size remains 32 and the total target remains 20000 optimizer steps. The original best checkpoint was archived locally before selecting a new best on the reviewed pool.

The unchanged step-4000 model was evaluated on both pools before further optimization:

| Pool | Images | AP50 | Detection F1 | E2E F1 |
| --- | ---: | ---: | ---: | ---: |
| Original preview | 95 | 92.35% | 74.82% | 27.95% |
| Individually reviewed | 105 | 98.92% | 88.39% | 42.28% |

This comparison changes annotation completeness, source composition, and OCR eligibility. It must not be described as a learning gain or as a controlled estimate of annotation error alone. The original curves remain under `validation/`; reviewed curves begin at step 4000 under `validation_reviewed/`. All aggregate baseline values are in checkpoint_transition.json.
