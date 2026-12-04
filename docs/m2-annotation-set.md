# Milestone 2 annotation set

20 images / 91 objects from the COCO subset, chosen to span the scene families in the subset rather than to be easy. Every image and every ground-truth mask is already exported locally, so each object here can be scored the moment it is annotated.

Selection: greedy set cover over scene families (transport, large animals, pets and birds, sport equipment, food, kitchen and dining, indoor living, street and outdoor, tools), then over categories, capped so no family or object count dominates. Includes 2 single-object images for the clean cases, 6 portrait images, and 11 images with an object smaller than 1% of the frame for the failure discussion.

Reproduce it with `python -m scripts.select_annotation_set --count 20 --out ../docs/m2-annotation-set.md` from `backend/`. Image 443844 replaces the script's 366178 by hand: it adds the skateboard category and a readable bench, at the cost of a second car frame.

| # | image id | objects | content | smallest / largest object |
| --- | --- | --- | --- | --- |
| 1 | 17207 | 5 | car×2, bus, person, motorcycle | 0.5% / 54.4% |
| 2 | 27932 | 1 | baseball glove | 22.3% / 22.3% |
| 3 | 33114 | 8 | airplane, parking meter×7 | 0.1% / 11.5% |
| 4 | 56288 | 3 | sandwich, keyboard, tv | 5.7% / 28.2% |
| 5 | 68078 | 4 | dog, bottle, toilet, sink | 0.9% / 22.6% |
| 6 | 78404 | 6 | person×3, bench, handbag×2 | 1.3% / 34.3% |
| 7 | 110972 | 1 | bear | 58.0% / 58.0% |
| 8 | 184384 | 6 | dining table, cup×2, orange, person, cake | 2.5% / 60.8% |
| 9 | 235241 | 7 | person×5, frisbee, umbrella | 0.4% / 38.9% |
| 10 | 246436 | 7 | person, cup, bowl×2, pizza, microwave, oven | 0.7% / 82.3% |
| 11 | 255483 | 3 | person, scissors, book | 1.6% / 40.1% |
| 12 | 263966 | 3 | horse, person, sheep | 3.3% / 29.7% |
| 13 | 289393 | 4 | bird, giraffe, cow, potted plant | 3.7% / 18.9% |
| 14 | 350054 | 5 | tv, cat, teddy bear×3 | 0.6% / 19.0% |
| 15 | 403565 | 3 | bicycle, backpack, person | 1.8% / 23.8% |
| 16 | 415716 | 7 | clock, chair×2, laptop, mouse, vase, couch | 0.1% / 11.9% |
| 17 | 440617 | 2 | train, traffic light | 0.5% / 15.7% |
| 18 | 443844 | 3 | person, bench, skateboard | 0.8% / 9.0% |
| 19 | 560911 | 5 | couch, cell phone, person, suitcase×2 | 0.2% / 49.6% |
| 20 | 561889 | 8 | broccoli×2, carrot×4, fork, knife | 0.3% / 20.2% |

Annotating every object in both conditions is 91 × 2 ≈ 182 scored masks, roughly 61 minutes of prompting and tracing per person at 20 s per object.

Split the list between annotators in alternating blocks, so every student records both conditions: the per-annotator report then compares methods within each student, which is the comparison the timing claim rests on.

Reach each image with the **Jump to id** field beside the image picker — type the id and press Enter. The picker itself lists all 291 subset images.
