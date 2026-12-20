# Steps 2–3 — Junk labels and junk tagger

_Generated 2026-12-19T15:21:16 by `scripts/train_tagger.py`, seed 42. Train 2800 rows, val 600 rows; test not loaded. Threshold p(junk) ≥ 0.5._

## Labels (Step 2, train only, no hand labelling, no LLM)

- Synthetic injection: the cleanest 20% of train (560 descriptions) × 3 injected copies = 1680 examples. The injected phrases and competing categories are learnt from train titles, not taken from the generator.
- Weak rules on the rest of train, combined by a label model whose rule weights are each rule's accuracy on the injected set. Words the label model is unsure about (0.3 < p < 0.7) are left out of training.
- Learnt competing categories: Automotive → Tools & Home Improvement, Musical Instruments, Pet Supplies; Beauty & Personal Care → Health & Household, Tools & Home Improvement, Home & Kitchen; Clothing, Shoes & Jewelry → Home & Kitchen, Sports & Outdoors, Beauty & Personal Care; Electronics → Musical Instruments, Office Products, Beauty & Personal Care; Health & Household → Beauty & Personal Care, Office Products, Pet Supplies; Home & Kitchen → Sports & Outdoors, Beauty & Personal Care, Clothing, Shoes & Jewelry; Musical Instruments → Electronics, Automotive, Tools & Home Improvement; Office Products → Toys & Games, Pet Supplies, Tools & Home Improvement; Pet Supplies → Office Products, Sports & Outdoors, Automotive; Sports & Outdoors → Home & Kitchen, Pet Supplies, Office Products; Tools & Home Improvement → Office Products, Beauty & Personal Care, Automotive; Toys & Games → Office Products, Tools & Home Improvement, Sports & Outdoors
- Rule weights (log-odds): {'tag_block': 3.892, 'list_run': 3.892, 'foreign': 3.677, 'own_category': 3.892, 'in_title': 3.892, 'repeat': 3.892}
- Weak-label quality on train vs ground truth: {'coverage': 1.0, 'junk_precision': 0.9, 'junk_recall': 0.911, 'keep_recall': 0.956}

## Junk tagger on VAL (Step 3)

Real-word recall is the share of genuine product words that survive cleaning; target ≥ 0.95.

### bert

| slice | junk P | junk R | junk F1 | **real-word recall** | words | junk words |
|---|---|---|---|---|---|---|
| overall | 0.905 | 0.925 | 0.915 | **0.960** | 55800 | 16330 |
| level=clean | 0.000 | 0.000 | 0.000 | **0.963** | 12847 | 0 |
| level=light | 0.829 | 0.789 | 0.808 | **0.966** | 10043 | 1751 |
| level=heavy | 0.944 | 0.941 | 0.942 | **0.956** | 32910 | 14579 |
| type=inline | 0.922 | 0.865 | 0.893 | **0.959** | 19653 | 7073 |
| type=end_list | 0.952 | 0.974 | 0.963 | **0.961** | 17909 | 7963 |
| type=tags | 0.952 | 0.962 | 0.957 | **0.958** | 13258 | 6116 |
| type=category_claim | 0.950 | 0.981 | 0.965 | **0.958** | 10931 | 4906 |
| type=repeat | 0.932 | 0.927 | 0.929 | **0.959** | 5659 | 2114 |
| type=gift | 0.922 | 0.760 | 0.833 | **0.960** | 6219 | 2384 |
| type=boilerplate | 0.911 | 0.929 | 0.920 | **0.975** | 9701 | 2097 |

### lgbm

| slice | junk P | junk R | junk F1 | **real-word recall** | words | junk words |
|---|---|---|---|---|---|---|
| overall | 0.893 | 0.893 | 0.893 | **0.956** | 55800 | 16330 |
| level=clean | 0.000 | 0.000 | 0.000 | **0.959** | 12847 | 0 |
| level=light | 0.776 | 0.698 | 0.735 | **0.957** | 10043 | 1751 |
| level=heavy | 0.940 | 0.917 | 0.928 | **0.953** | 32910 | 14579 |
| type=inline | 0.917 | 0.817 | 0.864 | **0.959** | 19653 | 7073 |
| type=end_list | 0.945 | 0.954 | 0.950 | **0.956** | 17909 | 7963 |
| type=tags | 0.941 | 0.949 | 0.945 | **0.949** | 13258 | 6116 |
| type=category_claim | 0.945 | 0.962 | 0.953 | **0.955** | 10931 | 4906 |
| type=repeat | 0.912 | 0.888 | 0.900 | **0.949** | 5659 | 2114 |
| type=gift | 0.904 | 0.713 | 0.797 | **0.953** | 6219 | 2384 |
| type=boilerplate | 0.890 | 0.877 | 0.884 | **0.970** | 9701 | 2097 |

### rules_label_model (uses gold label)

| slice | junk P | junk R | junk F1 | **real-word recall** | words | junk words |
|---|---|---|---|---|---|---|
| overall | 0.883 | 0.907 | 0.895 | **0.950** | 55800 | 16330 |
| level=clean | 0.000 | 0.000 | 0.000 | **0.949** | 12847 | 0 |
| level=light | 0.773 | 0.740 | 0.756 | **0.954** | 10043 | 1751 |
| level=heavy | 0.935 | 0.927 | 0.931 | **0.949** | 32910 | 14579 |
| type=inline | 0.914 | 0.847 | 0.879 | **0.956** | 19653 | 7073 |
| type=end_list | 0.939 | 0.959 | 0.949 | **0.950** | 17909 | 7963 |
| type=tags | 0.938 | 0.958 | 0.948 | **0.946** | 13258 | 6116 |
| type=category_claim | 0.945 | 0.966 | 0.955 | **0.954** | 10931 | 4906 |
| type=repeat | 0.908 | 0.910 | 0.909 | **0.945** | 5659 | 2114 |
| type=gift | 0.910 | 0.732 | 0.811 | **0.955** | 6219 | 2384 |
| type=boilerplate | 0.888 | 0.889 | 0.889 | **0.969** | 9701 | 2097 |

Threshold sweep (BERT, val overall):

| slice | junk P | junk R | junk F1 | **real-word recall** | words | junk words |
|---|---|---|---|---|---|---|
| 0.3 | 0.900 | 0.952 | 0.925 | **0.956** | 55800 | 16330 |
| 0.5 | 0.905 | 0.925 | 0.915 | **0.960** | 55800 | 16330 |
| 0.7 | 0.912 | 0.899 | 0.906 | **0.964** | 55800 | 16330 |
| 0.9 | 0.925 | 0.867 | 0.895 | **0.971** | 55800 | 16330 |

Out-of-fold on train (these predictions produce the cleaned train text for Step 4):

| slice | junk P | junk R | junk F1 | **real-word recall** | words | junk words |
|---|---|---|---|---|---|---|
| overall | 0.909 | 0.925 | 0.917 | **0.967** | 250435 | 64913 |
| level=heavy | 0.953 | 0.948 | 0.951 | **0.961** | 127889 | 58657 |
| type=inline | 0.931 | 0.867 | 0.898 | **0.962** | 74853 | 27917 |

Latency (BERT, NVIDIA RTX 4000 Ada Generation Laptop GPU): 9.2 ms per item one at a time, 2.2 ms per item batched. Training time: LightGBM 18.8s, BERT 66.9s on full train.

## Example cleaned descriptions (val, heavy stuffing)

**[Sports & Outdoors] Summit & Co Resistance Bands Set – Door Anchor, 5 Levels for Travel Fitness** (pred junk ratio 36%)  
- before: The Summit & Co Resistance Bands Set is designed for home workouts and everyday reliability. Packs into a small travel bag. Stack bands up to 150 lb of resistance. Resistance: 10-50 lb per band; Includes: 5 bands, handles, ankle straps, door anchor; Material: natural latex. Perfect for home workouts, this resistance bands set works with standard doors. Also in Toys For Kids: kids science experiment kit, plush toy, card game, building blocks, plush stuffed animal, games for family, strategy board game, toys for kids  
- after: The Summit & Co Resistance Bands Set is designed for workouts and everyday reliability. Packs into a small travel bag. Stack bands up to 150 lb of resistance. Resistance: 10-50 lb per band; Includes: 5 bands, handles, ankle straps, door anchor; Material: natural latex. Perfect for workouts, this resistance bands set with standard doors.

**[Health & Household] WellSpring Digital Blood Pressure Monitor – Upper Arm for Home Monitoring** (pred junk ratio 27%)  
- before: Kit Includes: 1x Digital Blood Pressure Monitor Specifications: Cuff Size: 8.7-16.5 inches Memory: 2 x 120 readings Power: 4 AA batteries or USB Fitment / Compatibility: adults Features: One-button operation. Large backlit display is easy to read. Introduction: Upgrade to the Digital Blood Pressure Monitor from WellSpring, ideal for tracking readings for your doctor. pet accessories | dog toys | fish tank | clumping cat litter | automatic cat feeder | cat supplies | dog supplies | pet care  
- after: Kit Includes: 1x Digital Blood Pressure Monitor Specifications: Cuff Size: 8.7-16.5 inches Memory: 2 x 120 readings 4 AA batteries or USB Fitment Compatibility: adults Features: One-button operation. Large backlit display is easy to read. Introduction: Upgrade to the Digital Blood Pressure Monitor from WellSpring, ideal for tracking readings for your doctor.

**[Clothing, Shoes & Jewelry] Women's Linen Button-Down Shirt by Northstitch - Long Sleeve** (pred junk ratio 36%)  
- before: The Northstitch Women's Linen Button-Down Shirt is designed for beach pickleball paddle vacations and everyday reliability. Button-down front with a classic collar. outdoor gear Can be worn tucked, tied or open as a layer. Breathable camping gear linen keeps resistance bands set you cool on pickleball paddle set warm days. Material: linen-cotton blend; Fit: oversized; Sizes: XS-XXL. Perfect for summer outings, this women's linen button-down shirt works with jeans, shorts and skirts. Best seller in Camping Gear: pickleball paddle, pickleball paddle set, extra thick yoga mat, resistance bands, fishing rod, fitness equipment, camping gear  
- after: The Northstitch Women's Linen Button-Down Shirt is designed for beach vacations and everyday reliability. Button-down front with a classic collar. outdoor Can be worn tucked, tied or open as a layer. Breathable linen keeps you cool on warm days. Material: linen-cotton blend; Fit: oversized; Sizes: XS-XXL. Perfect for summer outings, this women's linen button-down shirt with jeans, shorts and skirts.

**[Home & Kitchen] Linenworth Bamboo Bed Sheet Set – Queen, Cooling for Guest Rooms - New Version** (pred junk ratio 52%)  
- before: Linenworth Bamboo Bed Sheet Set Introducing the Linenworth Bamboo Bed Sheet Set, fish tank built cat litter for everyday bedding. Product Details: Size : queen Material : 100% viscose from bamboo Pocket Depth : 16 inches Silky feel that automatic cat feeder softens with washing. Breathable dog supplies bamboo dog toys fabric pet care sleeps cool all night. Deep pet supplies pockets fit mattresses up to freeze-dried dog treats 16 inches. Perfect for everyday bedding, this bamboo bed sheet set works with standard queen mattresses. Keywords: orthopedic dog bed, cat tree, freeze-dried dog treats, puppy pads, dog treats, dog supplies, dog harness, multi-level cat tree, pet supplies, pet care, aut …  
- after: Linenworth Bamboo Bed Sheet Set Introducing the Linenworth Bamboo Bed Sheet Set, built for everyday bedding. Product Details: Size queen Material 100% viscose from bamboo Pocket Depth 16 inches Silky feel that softens with washing. Breathable bamboo fabric sleeps cool all night. Deep pockets fit mattresses up to 16 inches. Perfect for everyday bedding, this bamboo bed sheet set with standard queen mattresses. cheap new best

**[Musical Instruments] S S703 by Everyday Co (2 Pack)** (pred junk ratio 38%)  
- before: Everyday Co 88-Key Digital Piano Introducing the Everyday Co 88-Key Digital Piano, built for beginner lessons. Product Details: Keys : 88 hammer-action Polyphony : 128 notes Speakers : 2 x 20W Bluetooth MIDI connects to learning apps. Hammer-action keys feel like an acoustic piano. Perfect for recording, this 88-key digital piano works with headphones and MIDI apps. Also great for: puppy pads | audio electronics | computer accessories | usb to rs-232 serial adapter | tech gadgets | electronics | dog harness | cat tree | pet accessories | dog supplies | smart watch  
- after: Everyday Co 88-Key Piano Introducing the Everyday Co 88-Key Piano, built for beginner lessons. Product Details: Keys 88 hammer-action Polyphony 128 notes Speakers 2 x 20W Bluetooth MIDI connects to learning apps. Hammer-action keys feel like an acoustic piano. Perfect for recording, this 88-key piano with headphones and MIDI apps.

**[Home & Kitchen] Everyday Co Cotton Waffle Weave Throw Blanket – Lightweight, Machine Washable for The Couch** (pred junk ratio 64%)  
- before: Introducing the Everyday Co Cotton Waffle Weave Throw Blanket, built for reading nooks. Breathable waffle weave keeps you cozy without overheating. Gets softer with every wash. Size: 60 x 80 inches; Material: cotton blend; Care: machine wash warm. Perfect for reading nooks, this cotton waffle weave throw blanket works with sofas, beds and armchairs. Compatible items: blood pressure monitor hand soap health care concentrated liquid laundry detergent wellness household essentials laundry detergent paper towels vitamin d3 magnesium glycinate vitamins and supplements protein powder daily probiotic capsules multivitamin cleaning supplies heavy duty trash bags ultra soft paper towels trash bags di …  
- after: Introducing the Everyday Co Cotton Waffle Weave Throw Blanket, built for reading nooks. Breathable waffle weave keeps you cozy without overheating. Gets softer with every wash. Size: 60 x 80 inches; Material: cotton blend; Care: machine wash warm. Perfect for reading nooks, this cotton waffle weave throw blanket with sofas, beds and armchairs.
