# Step 1 — EDA: product catalog and keyword stuffing

_Generated 2026-12-19T15:03:09 by `scripts/eda.py` with `default.yaml`, seed 42. Analysed **train + val only (3400 rows)**; the test split was not loaded._

> **Data note:** this is the synthetic catalog from `scripts/generate_synthetic.py`. Because it is synthetic, we know exactly which words were injected (`gt_junk_spans`), so the stuffing signals below can be scored against ground truth. A real catalog will not have this, and its stuffing will be messier.

## 1. Splits

Time-based split on `listing_date` (spam trends drift): **train** 2800 rows (2024-01-01 → 2025-06-16), **val** 600 rows (2025-05-25 → 2025-10-16), **test** 600 rows (2025-09-11 → 2026-02-17). Saved to `data/splits.csv`.

Class counts per split (a time split is not stratified, so check that every class reaches val/test):

| product_cat | train | val | test |
|---|---|---|---|
| Automotive | 240 | 56 | 59 |
| Beauty & Personal Care | 252 | 60 | 41 |
| Clothing, Shoes & Jewelry | 285 | 46 | 64 |
| Electronics | 314 | 67 | 67 |
| Health & Household | 217 | 39 | 48 |
| Home & Kitchen | 305 | 66 | 59 |
| Musical Instruments | 155 | 36 | 52 |
| Office Products | 170 | 49 | 40 |
| Pet Supplies | 212 | 42 | 40 |
| Sports & Outdoors | 206 | 51 | 45 |
| Tools & Home Improvement | 236 | 42 | 41 |
| Toys & Games | 208 | 46 | 44 |

## 2. Lengths

| field | mean | p05 | p25 | p50 | p75 | p95 | max |
|---|---|---|---|---|---|---|---|
| title_words | 10.200 | 4.000 | 6.000 | 10.000 | 13.000 | 18.000 | 35.000 |
| desc_words | 90.100 | 50.000 | 61.000 | 80.000 | 112.000 | 163.000 | 257.000 |
| desc_chars_raw | 762.500 | 397.950 | 565.000 | 692.000 | 919.250 | 1286.000 | 2095.000 |

HTML markup is on average **19%** of the raw `product_desc` characters; 15% of descriptions are plain text.

## 3. `product_cat` balance

12 flat categories, max/min ratio **1.99** (mild imbalance).

| product_cat | rows |
|---|---|
| Electronics | 381 |
| Home & Kitchen | 371 |
| Clothing, Shoes & Jewelry | 331 |
| Beauty & Personal Care | 312 |
| Automotive | 296 |
| Tools & Home Improvement | 278 |
| Sports & Outdoors | 257 |
| Health & Household | 256 |
| Pet Supplies | 254 |
| Toys & Games | 254 |
| Office Products | 219 |
| Musical Instruments | 191 |

## 4. Duplicates

- rows with dup title: **222**
- rows with dup desc: **212**
- rows with dup title and desc: **80**
- descs with conflicting labels: **0**
- near dup title pairs cos gt 0.9: **565**

The duplicated descriptions are relistings (the same description with a lightly edited title). Before Step 4, group them so that one product cannot appear in both train and test.

## 5. How much stuffing is there?

Signals per description (word-category statistics fitted on **train titles only**):

- **list share**: share of words inside runs of 4 or more short items separated by `, | ; /`
- **tag blocks**: count of `Tags:` / `Keywords:` / `Search Terms:` / `You may also like:` headers
- **rep bigram**: share of repeated content-word bigrams
- **foreign share**: share of known words with p(label | word) < 0.15 and another category above 0.6
- **high-entropy share**: share of words whose category distribution is spread out (normalised entropy > 0.6)
- **title–desc sim / tail sim**: TF-IDF cosine of the title with the whole description and with its last 30%

Prevalence of each rule. Thresholds are in `configs/default.yaml` (`eda.rule_thresholds`). They were chosen by looking at the signal distributions; on real data, calibrate them on a small hand-checked sample. A description is flagged when enough rules vote for it:

- tag block present: **26.3%**
- list share > 0.2: **34.9%**
- rep bigram (non-title) > 0.05: **41.8%**
- foreign share > 0.25: **48.9%**
- tail sim < 0.15: **59.2%**
- rule flag (>= 1 votes): **70.6%**

By roughly this estimate, **~71%** of descriptions in train + val carry some stuffing.

By category (rule flag rate, mean foreign share, mean title–desc similarity):

| product_cat | n | rule_flag | foreign | sim |
|---|---|---|---|---|
| Electronics | 381 | 0.824 | 0.263 | 0.274 |
| Musical Instruments | 191 | 0.754 | 0.290 | 0.353 |
| Beauty & Personal Care | 312 | 0.721 | 0.279 | 0.319 |
| Home & Kitchen | 371 | 0.714 | 0.311 | 0.311 |
| Office Products | 219 | 0.712 | 0.302 | 0.303 |
| Automotive | 296 | 0.696 | 0.277 | 0.340 |
| Health & Household | 256 | 0.691 | 0.270 | 0.346 |
| Pet Supplies | 254 | 0.689 | 0.305 | 0.349 |
| Tools & Home Improvement | 278 | 0.680 | 0.263 | 0.316 |
| Sports & Outdoors | 257 | 0.677 | 0.280 | 0.316 |
| Clothing, Shoes & Jewelry | 331 | 0.650 | 0.259 | 0.340 |
| Toys & Games | 254 | 0.626 | 0.263 | 0.360 |

By quarter. Stuffing increases over time, which is why the split is by time:

| quarter | n | rule_flag | foreign |
|---|---|---|---|
| 2024Q1 | 472 | 0.604 | 0.245 |
| 2024Q2 | 543 | 0.700 | 0.258 |
| 2024Q3 | 493 | 0.667 | 0.266 |
| 2024Q4 | 528 | 0.699 | 0.276 |
| 2025Q1 | 488 | 0.719 | 0.290 |
| 2025Q2 | 464 | 0.731 | 0.295 |
| 2025Q3 | 410 | 0.839 | 0.340 |
| 2025Q4 | 2 | 1.000 | 0.242 |

Categories that the foreign words come from (the "trending" sources sellers copy from):

| source_category | foreign_words |
|---|---|
| Tools & Home Improvement | 7114 |
| Electronics | 5788 |
| Health & Household | 5699 |
| Toys & Games | 4342 |
| Clothing, Shoes & Jewelry | 3936 |
| Sports & Outdoors | 3859 |
| Beauty & Personal Care | 3858 |
| Home & Kitchen | 3737 |
| Musical Instruments | 2978 |
| Office Products | 2789 |
| Pet Supplies | 2754 |
| Automotive | 2130 |

The highest-entropy title words are generic and not junk, which is why entropy alone is a weak signal: `homeline` (0.98), `collection` (0.98), `grey` (0.98), `brightly` (0.98), `zentrix` (0.98), `version` (0.98), `compatible` (0.98), `everyday` (0.98), `nova` (0.98), `kaimo` (0.98), `ozzo` (0.98), `goods` (0.97), `primo` (0.97), `ultra` (0.97), `beige` (0.97)

## 6. Signal quality against synthetic ground truth

Ground truth: **56.6%** of train + val descriptions contain injected or gift-spam words; in those, on average **35.9%** of the words are junk. The rule flag reaches precision **0.76** and recall **0.94**.

| signal | spearman_vs_junk_ratio | auc_stuffed |
|---|---|---|
| sig_list_share | 0.769 | 0.830 |
| sig_tag_blocks | 0.639 | 0.732 |
| sig_rep_bigram | 0.473 | 0.704 |
| sig_foreign_share | 0.881 | 0.948 |
| sig_high_entropy_share | -0.044 | 0.491 |
| sig_title_desc_sim | -0.346 | 0.670 |
| sig_tail_sim | -0.638 | 0.809 |
| sig_rep_trigram | 0.283 | 0.611 |
| sig_mean_entropy | -0.098 | 0.463 |
| stuff_score | 0.771 | 0.871 |

Rule-flag recall by stuffing type (`boilerplate` is same-category seller text and does not count as stuffing):

| type | recall |
|---|---|
| heavy | 0.982 |
| inline | 0.909 |
| end_list | 0.993 |
| tags | 1.000 |
| category_claim | 1.000 |
| boilerplate | 0.803 |
| repeat | 0.977 |
| gift | 0.891 |

## 7. The 20 most-stuffed descriptions (by composite score)

**1. [Pet Supplies] Everyday Co Adjustable Front Clip Reflective No-Pull Dog Harness, Compatible with standard leashes**  
score=2.12 · list=0.81 · tags=2 · rep2=0.30 · foreign=0.67 · entropy=0.29 · sim=0.17 · tail_sim=0.00  
> Upgrade to the No-Pull Dog Harness from Everyday Co, ideal for training. Padded chest plate prevents chafing. Front clip discourages pulling. Sizes: XS-XL; Material: padded oxford nylon; Clips: front and back. Perfect for training, this no-pull dog harness works with standard leashes. Compatible items: kids gifts / magnetic building tiles set / car care / led headlight bulbs /  …  experiment kit, portable tire inflator air compressor, car phone mount, toys for kids, remote control car, brake pads, automotive replacement parts, magnetic building tiles set, car jump starter pack

**2. [Health & Household] Edge S656 by Everyday Co (New Version)**  
score=2.05 · list=0.63 · tags=2 · rep2=0.22 · foreign=0.57 · entropy=0.28 · sim=0.02 · tail_sim=0.00  
> Kit Includes: 1x Concentrated Liquid Laundry Detergent Specifications: Loads: 64 Size: 64 fl oz Scent: unscented Fitment / Compatibility: standard and high-efficiency washers Features: Works in all machines including HE. Free of dyes and perfumes. Introduction: Introducing the Everyday Co Concentrated Liquid Laundry Detergent, built for everyday laundry. Also great for: kitchen … tchen essentials , programmable drip coffee maker , stand mixer , blackout curtains , knife set , nonstick ceramic frying pan , food storage containers , home and kitchen , digital air fryer , bedding

**3. [Office Products] Zentrix Neo S488 – Grey**  
score=2.05 · list=0.66 · tags=2 · rep2=0.33 · foreign=0.56 · entropy=0.28 · sim=0.04 · tail_sim=0.00  
> Zentrix Mesh Desk Organizer The Zentrix Mesh Desk Organizer is designed for classrooms and everyday reliability. Product Details: Compartments : 5 plus drawer Material : powder-coated steel mesh Size : 13 x 11 x 8 inches Keeps files, pens and supplies within reach. Sturdy steel mesh resists bending. Sliding drawer for small items. Perfect for home offices, this mesh desk organi … ruments, capo, ukulele, drum sticks, phosphor bronze acoustic guitar strings, studio microphone, 88-key digital piano, digital piano, overdrive guitar effects pedal, guitar strings, guitar accessories

**4. [Clothing, Shoes & Jewelry] Lite S330 by Zentrix (New Version)**  
score=2.05 · list=0.70 · tags=2 · rep2=0.31 · foreign=0.67 · entropy=0.22 · sim=0.04 · tail_sim=0.00  
> Zentrix Men's Lightweight Running Shoes Upgrade to the Men's Lightweight Running Shoes from Zentrix, ideal for walking. Product Details: Upper : knit mesh Sole : EVA foam Sizes : 6.5-13 Responsive foam midsole cushions every stride. Breathable knit upper keeps feet cool. Perfect for walking, this men's lightweight running shoes works with standard and wide feet. You may also li … akeup, self care, ceramic hair straightener, eyelash curler, ionic hair dryer, hair care, hair straightener, beauty products, mineral sunscreen spf 50, retinol cream, makeup brush set, vitamin c serum

**5. [Home & Kitchen] Linenworth Digital Air Fryer – Dishwasher Safe Basket for Quick Weeknight Dinners**  
score=2.02 · list=0.71 · tags=2 · rep2=0.29 · foreign=0.72 · entropy=0.24 · sim=0.19 · tail_sim=0.02  
> Introducing the Linenworth Digital Air Fryer, built for reheating leftovers. One-touch presets for fries, chicken and fish. Nonstick basket is dishwasher safe. Capacity: 4 quarts; Power: 1700W; Temperature: 180-400F. Perfect for frozen snacks, this digital air fryer works with standard 120V outlets. You may also like: daily probiotic capsules / heavy duty trash bags / hand soap … d3 5000 iu softgels, ultra soft paper towels, trash bags, cleaning supplies, digital blood pressure monitor, wellness, blood pressure monitor, magnesium glycinate, vitamins and supplements, probiotics

**6. [Tools & Home Improvement] Zentrix Ultra 798 – Green**  
score=1.99 · list=0.72 · tags=2 · rep2=0.19 · foreign=0.62 · entropy=0.30 · sim=0.03 · tail_sim=0.00  
> Zentrix Mechanics Tool Set Upgrade to the Mechanics Tool Set from Zentrix, ideal for auto repair. Product Details: Pieces : 216 Drive Sizes : 1/4, 3/8, 1/2 inch Material : chrome vanadium steel 72-tooth ratchets work in tight spaces. Laser-etched sizes are easy to read. Perfect for auto repair, this mechanics tool set works with SAE and metric fasteners. Also great for: glass f …  , home and kitchen , automotive replacement parts , programmable drip coffee maker , glass food storage containers set , seat covers , kitchen essentials , nonstick ceramic frying pan , tire inflator

**7. [Tools & Home Improvement] Neo X52 by HomeLine Basics (2025 Model)**  
score=1.96 · list=0.59 · tags=2 · rep2=0.25 · foreign=0.73 · entropy=0.29 · sim=0.04 · tail_sim=0.00  
> Introduction: The HomeLine Basics Video Doorbell Camera is designed for package monitoring and everyday reliability. Perfect for package monitoring, this video doorbell camera works with Alexa and Google Assistant. Product Details: See and talk to visitors from your phone. Color night vision. Motion alerts with person detection. Specifications: Resolution: 2K Power: rechargeabl … ner, car care, floor mats, portable tire inflator air compressor, car phone mount, seat covers, ceramic front brake pads set, jump starter, 4k dash cam front and rear, auto parts, car vacuum, dash cam

**8. [Clothing, Shoes & Jewelry] Ozzo Pro X449 – Black**  
score=1.94 · list=0.46 · tags=2 · rep2=0.34 · foreign=0.59 · entropy=0.24 · sim=0.03 · tail_sim=0.00  
> Ozzo Men's Lightweight Running Shoes Upgrade to the Men's Lightweight Running Shoes from Ozzo, ideal for walking. Product Details: Upper : knit mesh Sole : EVA foam Sizes : 6.5-13 Breathable knit upper keeps feet cool. Grippy rubber outsole for wet and dry surfaces. Responsive foam midsole cushions every stride. Perfect for walking, this men's lightweight running shoes works wi … pack, yoga mat, camping tent, insulated stainless steel water bottle, camping gear, extra thick yoga mat, gym accessories, fitness equipment, 4 person dome camping tent, fishing rod, pickleball paddle

**9. [Clothing, Shoes & Jewelry] Primo Goods Cubic Zirconia Neo X727**  
score=1.93 · list=0.65 · tags=2 · rep2=0.29 · foreign=0.55 · entropy=0.27 · sim=0.17 · tail_sim=0.00  
> Primo Goods Sterling Silver Pendant Necklace Introducing the Primo Goods Sterling Silver Pendant Necklace, built for anniversaries. Product Details: Metal : 925 sterling silver Chain : 20 inches Stone : cubic zirconia Delicate cable chain with a lobster clasp. Arrives in a gift box. Hypoallergenic and nickel free. Perfect for anniversaries, this sterling silver pendant necklace … thick yoga mat, outdoor gear, water bottle, gym accessories, camping gear, adjustable dumbbells, resistance bands, fitness equipment, yoga mat, exercise equipment, jump rope, camping tent, fishing rod

**10. [Pet Supplies] Everyday Co Air 425 – White**  
score=1.92 · list=0.58 · tags=2 · rep2=0.28 · foreign=0.49 · entropy=0.27 · sim=0.01 · tail_sim=0.00  
> Introduction: Introducing the Everyday Co Clumping Cat Litter, built for multi-cat households. Perfect for automatic litter boxes, this clumping cat litter works with standard and self-cleaning litter boxes. Product Details: 99% outdoor gear dust resistance bands set free. fishing rod Locks in gym accessories odors for 10 days. Specifications: Weight: 25 lb Type: bentonite clay …  fitness equipment; jump rope; yoga mat; resistance bands; exercise equipment; adjustable dumbbells; insulated stainless steel water bottle; resistance bands set; camping tent; adjustable dumbbell set

**11. [Sports & Outdoors] Primo Goods Lite 35 Collection, Grey**  
score=1.92 · list=0.53 · tags=2 · rep2=0.28 · foreign=0.68 · entropy=0.20 · sim=0.04 · tail_sim=0.00  
> Kit Includes: 1x 4 Person Dome Camping Tent Specifications: Capacity: 6 person Floor Size: 9 x 7 ft Water Rating: 2000mm Fitment / Compatibility: three-season use Features: Full rainfly with taped seams keeps you fleece pullover hoodie dry. Sets fashion accessories up in about 10 minutes with color-coded sterling silver pendant necklace poles. Introduction: Upgrade to shoes the … rossbody bag; jewelry; fashion accessories; leggings; sterling silver pendant necklace; sterling silver necklace; womens dresses; sunglasses; fleece pullover hoodie; leather crossbody bag; mens hoodie

**12. [Pet Supplies] Multi-Level Cat Tree by PawHaven - Sisal Posts | 54 Inch**  
score=1.88 · list=0.70 · tags=2 · rep2=0.32 · foreign=0.64 · entropy=0.24 · sim=0.28 · tail_sim=0.00  
> Introduction: Introducing the PawHaven Multi-Level Cat Tree, built for indoor cats. Perfect for indoor cats, this multi-level cat tree works with cats up to 20 lb. Product Details: Sisal-wrapped posts satisfy scratching instincts. Cozy condo for napping. Wide base for stability. Specifications: Height: 68 inches Posts: natural sisal Features: condo, hammock, 2 perches Package C … trategy board game, slime kit, card game, toys and games, magnetic building tiles set, games for family, kids gifts, board games for family, puzzle 1000 pieces, stem toys, remote control monster truck

**13. [Pet Supplies] Primo Goods Edge 28 Collection, Beige**  
score=1.85 · list=0.59 · tags=2 · rep2=0.19 · foreign=0.69 · entropy=0.27 · sim=0.05 · tail_sim=0.00  
> Kit Includes: 1x Clumping Cat Litter Specifications: Weight: 40 lb Type: bentonite clay Scent: lavender Fitment / Compatibility: standard and self-cleaning litter boxes Features: Forms tight clumps for easy scooping. Locks in odors for 10 days. Introduction: The Primo Goods Clumping Cat Litter is designed for multi-cat households and everyday reliability. Also great for: multiv … ; blood pressure monitor; daily probiotic capsules; health care; vitamin d3 5000 iu softgels; digital blood pressure monitor; concentrated liquid laundry detergent; probiotics; ultra soft paper towels

**14. [Automotive] AxleWorks LED Headlight Bulbs (6500K, Plug and Play)**  
score=1.83 · list=0.75 · tags=2 · rep2=0.22 · foreign=0.66 · entropy=0.26 · sim=0.17 · tail_sim=0.00  
> Kit Includes: 1x LED Headlight Bulbs Specifications: Bulb Size: 9005 Color: 6500K cool white Brightness: 12000 lumens per pair Fitment / Compatibility: most cars, trucks and SUVs with H11 sockets Features: Installs in minutes with no adapters. Built-in fan keeps the chip cool. Introduction: Introducing the AxleWorks LED Headlight Bulbs, built for night driving. Compatible items … oothbrush, desk organizer, magnetic dry erase whiteboard, file folders, hair straightener, retinol cream, school supplies, mineral sunscreen spf 50, makeup brush set, nail polish, skincare, stationery

**15. [Clothing, Shoes & Jewelry] Primo Goods Nova 762 – Green**  
score=1.79 · list=0.70 · tags=2 · rep2=0.21 · foreign=0.60 · entropy=0.23 · sim=0.08 · tail_sim=0.00  
> Primo Goods Women's Linen Button-Down Shirt Introducing the Primo Goods Women's Linen Button-Down Shirt, built for beach vacations. Product Details: Material : 100% linen Fit : relaxed Sizes : S-XL Breathable linen keeps you cool on warm days. Button-down front with a classic collar. Perfect for the office, this women's linen button-down shirt works with jeans, shorts and skirt … ands set, vitamin c face serum, makeup, self care, sonic electric toothbrush, resistance bands, 4 person dome camping tent, hair straightener, makeup brushes, ionic hair dryer, adjustable dumbbell set

**16. [Sports & Outdoors] IronCrest Adjustable Dumbbell Set – Space Saving, 5-52.5 lb, Quick Select Dial for Full-Body Workouts**  
score=1.76 · list=0.71 · tags=1 · rep2=0.32 · foreign=0.73 · entropy=0.23 · sim=0.21 · tail_sim=0.00  
> IronCrest Adjustable Dumbbell Set Introducing the IronCrest Adjustable Dumbbell Set, built for home gyms. Product Details: Weight Range : 10-50 lb Increments : 2.5 lb Includes : 1 dumbbell and tray Turn the dial to change weight in seconds. Replaces 15 pairs of dumbbells. Durable molding around the plates for quieter workouts. Perfect for full-body workouts, this adjustable dum … household essentials, digital blood pressure monitor, vitamin d3, ultra soft paper towels, vitamins and supplements, magnesium glycinate, health care, protein powder, blood pressure monitor, hand soap

**17. [Office Products] Brightly Max X682 Kit, Grey**  
score=1.74 · list=0.64 · tags=1 · rep2=0.27 · foreign=0.50 · entropy=0.27 · sim=0.05 · tail_sim=0.00  
> Brightly Undated Weekly Planner Upgrade to the Undated Weekly Planner from Brightly, ideal for students. Product Details: Size : A5 Pages : 160 pages Paper : 100gsm Elastic closure and pen loop. Weekly and monthly layouts with goal pages. Thick paper stops ink bleed. Perfect for goal tracking, this undated weekly planner works with gel and fountain pens. Compatible items: cookw … ackout curtains, digital air fryer, non stick pan, nonstick ceramic frying pan, bedding, home and kitchen, bed sheets queen, bamboo bed sheet set, memory foam pillow, stainless steel kitchen knife set

**18. [Clothing, Shoes & Jewelry] HomeLine Basics Polished Finish X 510**  
score=1.72 · list=0.54 · tags=2 · rep2=0.28 · foreign=0.60 · entropy=0.24 · sim=0.10 · tail_sim=0.00  
> Introduction: Upgrade to the Electric Guitar Enamel Pin from HomeLine Basics, ideal for adding a musical touch to your outfit. Perfect for adding a musical touch to your outfit, this electric guitar enamel pin works with denim, canvas and most fabrics. Product Details: Polished finish for durability. Detailed depiction of an electric guitar. Secure clasp stays in place without  …  paper towels; probiotics; cleaning supplies; multivitamin; laundry detergent; health care; protein powder; vitamin d3 5000 iu softgels; vitamin d3; magnesium glycinate; digital blood pressure monitor

**19. [Sports & Outdoors] HomeLine Basics Quick Select Dial Space Saving Adjustable Dumbbell Set, Compatible with most weight benches**  
score=1.69 · list=0.76 · tags=1 · rep2=0.26 · foreign=0.68 · entropy=0.24 · sim=0.18 · tail_sim=0.00  
> HomeLine Basics Adjustable Dumbbell Set Introducing the HomeLine Basics Adjustable Dumbbell Set, built for strength training. Product Details: Weight Range : 10-50 lb Increments : 5 lb Includes : 1 dumbbell and tray Turn the dial to change weight in seconds. Replaces 15 pairs of dumbbells. Perfect for strength training, this adjustable dumbbell set works with most weight benche … hool supplies, office essentials, bluetooth label maker, desk organizer, womens fashion, file folders, womens dresses, shoes, jewelry, leggings, women's linen button-down shirt, undated weekly planner

**20. [Pet Supplies] Edge X99 by Kaimo (2025 Model)**  
score=1.65 · list=0.64 · tags=1 · rep2=0.27 · foreign=0.60 · entropy=0.26 · sim=0.04 · tail_sim=0.00  
> Kaimo Clumping Cat Litter The Kaimo Clumping Cat Litter is designed for multi-cat households and everyday reliability. Product Details: Weight : 40 lb Type : bentonite clay Scent : lavender 99% dust free. Locks in odors for 10 days. Forms tight clumps for easy scooping. Perfect for automatic litter boxes, this clumping cat litter works with standard and self-cleaning litter box … ment kit, toddler toys, remote control car, plush stuffed animal, board games for family, kids gifts, toys and games, action figures, puzzle 1000 pieces, games for family, remote control monster truck

## 8. The 20 cleanest descriptions

**1. [Pet Supplies] Furbright Condo Multi-Level Cat Tree, Compatible with cats up to 20 lb**  
score=-1.31 · list=0.00 · tags=0 · rep2=0.02 · foreign=0.08 · entropy=0.14 · sim=0.63 · tail_sim=0.75  
> Furbright Multi-Level Cat Tree Upgrade to the Multi-Level Cat Tree from Furbright, ideal for multi-cat homes. Product Details: Height : 68 inches Posts : natural sisal Features : condo, hammock, 2 perches Wide base for stability. Sisal-wrapped posts satisfy scratching instincts. Cozy condo for napping. Perfect for multi-cat homes, this multi-level cat tree works with cats up to 20 lb.

**2. [Toys & Games] Kidoodle 2-5 Players Strategy Board Game, Compatible with expansion packs sold separately**  
score=-1.29 · list=0.00 · tags=0 · rep2=0.03 · foreign=0.08 · entropy=0.17 · sim=0.63 · tail_sim=0.75  
> Introducing the Kidoodle Strategy Board Game, built for game clubs. Modular board makes each game different. Easy to learn rules with deep strategy. Players: 2-4; Play Time: 60 minutes; Ages: 10 and up. Perfect for game clubs, this strategy board game works with expansion packs sold separately.

**3. [Home & Kitchen] CasaPrime Induction Compatible Nonstick Ceramic Frying Pan, Compatible with gas, electric, ceramic and induction cooktops**  
score=-1.29 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.10 · entropy=0.23 · sim=0.59 · tail_sim=0.71  
> CasaPrime Nonstick Ceramic Frying Pan Introducing the CasaPrime Nonstick Ceramic Frying Pan, built for eggs and pancakes. Product Details: Diameter : 12 inches Coating : ceramic Oven Safe : up to 450F Even heat distribution with a thick aluminum core. Food slides off the ceramic coating with little or no oil. Perfect for searing vegetables, this nonstick ceramic frying pan works with gas, electric, ceramic and induction cooktops.

**4. [Toys & Games] BrickNest 60 Minutes 2-5 Players Ages 10+ Strategy Board Game, Compatible with expansion packs sold separately**  
score=-1.28 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.07 · entropy=0.16 · sim=0.66 · tail_sim=0.59  
> BrickNest Strategy Board Game Introducing the BrickNest Strategy Board Game, built for family game night. Product Details: Players : 2-5 Play Time : 60 minutes Ages : 10 and up Build settlements and trade resources to win. Easy to learn rules with deep strategy. Modular board makes each game different. Perfect for parties, this strategy board game works with expansion packs sold separately.

**5. [Health & Household] Clearwell Heavy Duty Trash Bags – Drawstring for Kitchen Trash Cans**  
score=-1.28 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.10 · entropy=0.18 · sim=0.67 · tail_sim=0.71  
> Clearwell Heavy Duty Trash Bags Upgrade to the Heavy Duty Trash Bags from Clearwell, ideal for yard waste. Product Details: Capacity : 30 gallon Count : 120 Thickness : 0.9 mil Tear-resistant film handles heavy loads. Drawstring closes and carries easily. Odor control. Perfect for kitchen trash cans, this heavy duty trash bags works with standard 13 gallon cans.

**6. [Health & Household] Heavy Duty Trash Bags by VitaCore - Drawstring | 120 Count | 13 Gallon**  
score=-1.27 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.04 · entropy=0.20 · sim=0.73 · tail_sim=0.59  
> VitaCore Heavy Duty Trash Bags Upgrade to the Heavy Duty Trash Bags from VitaCore, ideal for the garage. Product Details: Capacity : 30 gallon Count : 120 Thickness : 0.9 mil Odor control. Drawstring closes and carries easily. Perfect for the garage, this heavy duty trash bags works with standard 13 gallon cans.

**7. [Toys & Games] BrickNest Ages 10+ 2-5 Players 60 Minutes Strategy Board Game, Compatible with expansion packs sold separately**  
score=-1.26 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.10 · entropy=0.16 · sim=0.68 · tail_sim=0.56  
> Introduction: Introducing the BrickNest Strategy Board Game, built for family game night. Perfect for game clubs, this strategy board game works with expansion packs sold separately. Product Details: Modular board makes each game different. Easy to learn rules with deep strategy. Specifications: Players: 2-5 Play Time: 60 minutes Ages: 10 and up Package Contents: Strategy Board Game User Guide

**8. [Pet Supplies] Furbright Multi-Level Cat Tree – Condo, Sisal Posts for Multi-Cat Homes**  
score=-1.25 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.13 · entropy=0.14 · sim=0.68 · tail_sim=0.58  
> Introduction: Upgrade to the Multi-Level Cat Tree from Furbright, ideal for indoor cats. Perfect for multi-cat homes, this multi-level cat tree works with cats up to 20 lb. Product Details: Wide base for stability. Sisal-wrapped posts satisfy scratching instincts. Specifications: Height: 68 inches Posts: natural sisal Features: condo, hammock, 2 perches Package Contents: Multi-Level Cat Tree User Guide

**9. [Automotive] RoadMark - FWD 5 Lug ABS Sensor Cap Rear Wheel Bearing and Hub Assembly for 1996-2005 Toyota RAV4 (FWD, ABS models) | Rear Wheel Bearing and Hub Assembly 1997 1998 1999 2000 2001 2002 2003 2004 Replacement**  
score=-1.25 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.04 · entropy=0.13 · sim=0.50 · tail_sim=0.68  
> Upgrade to the Rear Wheel Bearing and Hub Assembly from RoadMark, ideal for restoring smooth wheel rotation. Pre-greased, sealed bearing ready to install. Built to meet or exceed OE specifications. Position: Rear; Lugs: 5 bolt; Flange Type: 3-bolt triangle. Perfect for replacing a noisy or worn bearing, this rear wheel bearing and hub assembly works with 1996-2005 Toyota RAV4 (FWD, ABS models).

**10. [Clothing, Shoes & Jewelry] Lumen Apparel Electric Guitar Enamel Pin – Polished Finish for Adding A Musical Touch To Your Outfit**  
score=-1.24 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.10 · entropy=0.27 · sim=0.66 · tail_sim=0.57  
> Introducing the Lumen Apparel Electric Guitar Enamel Pin, built for adding a musical touch to your outfit. Detailed depiction of an electric guitar. Secure clasp stays in place without damaging fabric. Dimensions: 1.25 x 0.6 inches; Material: soft enamel; Attachment: butterfly clasp. Perfect for adding a musical touch to your outfit, this electric guitar enamel pin works with denim, canvas and most fabrics.

**11. [Health & Household] Clearwell Heavy Duty Trash Bags – 120 Count, 13 Gallon for The Garage**  
score=-1.24 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.12 · entropy=0.20 · sim=0.65 · tail_sim=0.73  
> Upgrade to the Heavy Duty Trash Bags from Clearwell, ideal for kitchen trash cans. Odor control. Drawstring closes and carries easily. Tear-resistant film handles heavy loads. Capacity: 30 gallon; Count: 120; Thickness: 1.2 mil. Perfect for the garage, this heavy duty trash bags works with standard 13 gallon cans.

**12. [Health & Household] WellSpring Vitamin D3 5000 IU Softgels (360 Count)**  
score=-1.24 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.00 · entropy=0.20 · sim=0.61 · tail_sim=0.67  
> Kit Includes: 1x Vitamin D3 5000 IU Softgels Specifications: Count: 360 softgels Serving: 1 softgel daily Source: lanolin Fitment / Compatibility: adults Features: Third-party tested for purity. Easy-to-swallow softgels in olive oil. Introduction: Upgrade to the Vitamin D3 5000 IU Softgels from WellSpring, ideal for daily supplementation.

**13. [Musical Instruments] TonePilot Phosphor Bronze Acoustic Guitar Strings – 12-53, Light Gauge for Studio Recording**  
score=-1.24 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.12 · entropy=0.26 · sim=0.66 · tail_sim=0.75  
> Introduction: Introducing the TonePilot Phosphor Bronze Acoustic Guitar Strings, built for studio recording. Perfect for dreadnought and concert guitars, this phosphor bronze acoustic guitar strings works with 6-string acoustic guitars. Product Details: Warm, bright tone with clear projection. Corrosion-resistant coating extends string life. Specifications: Gauge: light 12-53 Material: phosphor bronze Pack: 1 set Package Contents: Phosphor Bronze Acoustic Guitar Strings User Guide

**14. [Pet Supplies] PawHaven Multi-Level Cat Tree – 54 Inch, Condo, Sisal Posts for Multi-Cat Homes**  
score=-1.23 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.08 · entropy=0.17 · sim=0.76 · tail_sim=0.54  
> PawHaven Multi-Level Cat Tree The PawHaven Multi-Level Cat Tree is designed for multi-cat homes and everyday reliability. Product Details: Height : 54 inches Posts : natural sisal Features : condo, hammock, 2 perches Cozy condo for napping. Sisal-wrapped posts satisfy scratching instincts. Wide base for stability. Perfect for multi-cat homes, this multi-level cat tree works with cats up to 20 lb.

**15. [Clothing, Shoes & Jewelry] Lumen Apparel Squat Proof Women's High Waist Leggings, Compatible with machine wash cold**  
score=-1.23 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.10 · entropy=0.17 · sim=0.62 · tail_sim=0.60  
> Introducing the Lumen Apparel Women's High Waist Leggings, built for yoga class. Opaque, squat-proof fabric. High waistband stays put during workouts. Material: 75% nylon, 25% spandex; Inseam: 25 inches; Sizes: XS-XXL. Perfect for running errands, this women's high waist leggings works with machine wash cold.

**16. [Pet Supplies] Furbright 40 lb Unscented Clumping Cat Litter, Compatible with standard and self-cleaning litter boxes**  
score=-1.23 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.17 · entropy=0.19 · sim=0.69 · tail_sim=0.72  
> Introducing the Furbright Clumping Cat Litter, built for automatic litter boxes. 99% dust free. Forms tight clumps for easy scooping. Weight: 40 lb; Type: bentonite clay; Scent: unscented. Perfect for multi-cat households, this clumping cat litter works with standard and self-cleaning litter boxes.

**17. [Health & Household] VitaCore Vitamin D3 5000 IU Softgels – Gluten Free, Non-GMO for Daily Supplementation**  
score=-1.22 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.05 · entropy=0.19 · sim=0.52 · tail_sim=0.63  
> Introducing the VitaCore Vitamin D3 5000 IU Softgels, built for daily supplementation. Supports bone, teeth and immune health. Third-party tested for purity. Count: 360 softgels; Serving: 1 softgel daily; Source: lanolin. Perfect for daily supplementation, this vitamin d3 5000 iu softgels works with adults.

**18. [Automotive] AxleWorks - FWD 5 Lug ABS Sensor Cap Rear Wheel Bearing and Hub Assembly for 1996-2005 Toyota RAV4 (FWD, ABS models) | Rear Wheel Bearing and Hub Assembly 1997 1998 1999 2000 2001 2002 2003 2004 Replacement**  
score=-1.22 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.03 · entropy=0.15 · sim=0.59 · tail_sim=0.63  
> AxleWorks Rear Wheel Bearing and Hub Assembly The AxleWorks Rear Wheel Bearing and Hub Assembly is designed for restoring smooth wheel rotation and everyday reliability. Product Details: Position : Rear Lugs : 4 bolt Flange Type : 3-bolt triangle Built to meet or exceed OE specifications. Includes ABS sensor cap where applicable. Perfect for replacing a noisy or worn bearing, this rear wheel bearing and hub assembly works with 1996-2005 Toyota RAV4 (FWD, ABS models).

**19. [Tools & Home Improvement] Fenwick Tools WiFi 4 Pack Works with Alexa Smart Plug, Compatible with Alexa, Google Assistant and SmartThings**  
score=-1.22 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.12 · entropy=0.27 · sim=0.69 · tail_sim=0.64  
> Fenwick Tools Smart Plug Upgrade to the Smart Plug from Fenwick Tools, ideal for fans. Product Details: Connection : 2.4GHz WiFi Max Load : 15A Count : 2 Voice control with Alexa and Google Assistant. Schedule lamps and appliances from your phone. Perfect for holiday lights, this smart plug works with Alexa, Google Assistant and SmartThings.

**20. [Automotive] RoadMark - ABS Sensor Cap FWD Rear Wheel Bearing and Hub Assembly for 1996-2005 Toyota RAV4 (FWD, ABS models) | Rear Wheel Bearing and Hub Assembly 1997 1998 1999 2000 2001 2002 2003 2004 Replacement**  
score=-1.21 · list=0.00 · tags=0 · rep2=0.00 · foreign=0.04 · entropy=0.16 · sim=0.58 · tail_sim=0.66  
> The RoadMark Rear Wheel Bearing and Hub Assembly is designed for replacing a noisy or worn bearing and everyday reliability. Built to meet or exceed OE specifications. Includes ABS sensor cap where applicable. Position: Rear; Lugs: 4 bolt; Flange Type: 4-bolt square. Perfect for restoring smooth wheel rotation, this rear wheel bearing and hub assembly works with 1996-2005 Toyota RAV4 (FWD, ABS models).
