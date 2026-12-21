# ASINCategorization: product-category classifier robust to keyword stuffing

Two-stage pipeline: a word-level **junk tagger** scores p(junk) for each `product_desc` word, then an
**MLP category classifier** runs on [title_emb, junk-weighted desc_emb, junk_ratio, title–desc cosine].

## Walkthrough: two listings through every step

The easiest way to understand this repo is to follow real listings from raw data to final prediction. We
follow two: one from the **training** data, which the models learn from, and one from the **test** data,
which the models are graded on and never see during training. All numbers below are real outputs of the
code in this repo.

### The two listings we follow

Sellers stuff `product_desc` with keywords from other categories so the listing shows up in more searches.
Both of our listings are **Musical Instruments**, both have titles that don't say what the product is, and
both are stuffed with Electronics keywords, but in different ways.

**Train listing `SYN01352`: a guitar pedal with a keyword list stuck on the end**

> **Title:** Kaimo S X599 Collection, Green
>
> **Description:** Kaimo Overdrive Guitar Effects Pedal. Upgrade to the Overdrive Guitar Effects Pedal from
> Kaimo, ideal for bass. Controls: level, drive, tone · Power: 9V DC adapter · Bypass: true bypass. Smooth,
> amp-like overdrive from clean boost to crunch. True bypass preserves your tone. Perfect for pedalboards, this
> overdrive guitar effects pedal works with standard 9V pedal power supplies. Kaimo is a leading retailer and
> distributor in musical instruments. … Our rapidly expanding product line includes Concert Ukulele Beginner
> Kit, Overdrive Guitar Effects Pedal, Hickory Drum Sticks and more. … *Compatible items: bluetooth speaker,
> 4k hdmi cable, bluetooth 5.3 wireless earbuds, laptop stand, smart watch fitness tracker, 1080p hd webcam,
> wireless earbuds, 20000mah portable power bank, power bank, usb c hub, electronics, computer accessories,
> audio electronics, noise cancelling headphones, mechanical gaming keyboard, fast phone charger, tech
> gadgets, phone accessories*

**Test listing `SYN02621`: drum sticks with keywords hidden inside the sentences**

> **Title:** Fretline Nova 831 – Black
>
> **Description:** Fretline Hickory Drum Sticks. Upgrade to *1080p hd webcam* the Hickory Drum Sticks from
> Fretline, ideal for *7-in-1 usb-c hub* rock and jazz. Size: 5A · Wood: American hickory · Tip: wood. Pairs
> matched *bluetooth speaker* for weight *gaming headset* and *usb to rs-232 serial adapter* pitch. *4k hdmi
> cable* Balanced *usb c hub* weight for control. Perfect for practice pads, this hickory drum sticks works
> with acoustic and electronic drum kits.

*Italics* = stuffed words.

| | Train listing `SYN01352` | Test listing `SYN02621` |
| --- | --- | --- |
| Product | guitar effects pedal | hickory drum sticks |
| How it's stuffed | an Electronics keyword list at the end (`Compatible items: …`) | Electronics keywords hidden inside sentences |
| Stuffed words | 49 of 162 (30%) | 21 of 72 (29%) |
| Other text | a 55-word company blurb from the seller: normal text, **not** spam | none |
| Role | the models **learn** from it | the models are **graded** on it |

The test listing is the harder case in two ways. Its junk sits inside real sentences, and drum sticks
never appear as a product anywhere in the training data. They are only mentioned in sellers' blurbs, like
the train listing's "Hickory Drum Sticks and more".

### The map

Each step is one script, and each script reads the outputs of the steps before it:

```mermaid
flowchart TD
    S0["Step 0 · generate_synthetic.py<br/>4,000 listings with ground-truth junk"] --> S1["Step 1 · eda.py<br/>measure stuffing, design rules"]
    S1 --> S2["Step 2 · train_tagger.py<br/>word labels without hand labelling"]
    S2 --> S3["Step 3 · train_tagger.py<br/>train the junk tagger"]
    S3 --> S4["Step 4 · run_comparison.py<br/>does cleaning help? A vs B vs C vs D"]
    S4 --> S5a["train_classifier.py<br/>production model D"]
    S5a --> S5["Step 5 · run_stretch.py<br/>vs one big model + when to ask a human"]
    S5 --> P["predict.py<br/>new listings"]
```

---

### How to read each step

Every step below has the same layout:

1. **In plain words**: what the step does, in one paragraph.
2. **What it produces for our two listings**: what goes in and the **actual output** the step produces for
   the train listing (`SYN01352`) and the test listing (`SYN02621`).
3. **Impact**: what changed for the listings because of this step.
4. **Across the data**: the same step summarised over all listings.

---

### Step 0: Create the data (`scripts/generate_synthetic.py`)

**In plain words:** We don't have real listings where we know which words are spam, so we built a realistic fake catalog of 4,000 products. We hid spam keywords in many of the descriptions and kept a record of exactly where we hid them. That record is our answer key for grading everything later. We then split the catalog by date: we learn from older listings and test on newer ones, the same way it would work in production.

**In:** nothing (the products, brands and spam phrases are defined inside the script).

**Out, train listing:** one row of `data/products.csv` and one row of `data/splits.csv`

```text
item_id          SYN01352
product_title    Kaimo S X599 Collection, Green
product_desc     <h2>Kaimo Overdrive Guitar Effects Pedal</h2> <p>Upgrade to the Overdrive Guitar Effects Pedal
                 from Kaimo, ideal for bass.</p> … <p>Kaimo is a leading retailer and distributor in musical
                 instruments. …</p> <p>Compatible items: bluetooth speaker, 4k hdmi cable, …, phone accessories</p>
product_cat      Musical Instruments
listing_date     2024-03-27
gt_junk_spans    [[513, 885, "boilerplate"], [893, 1270, "injected"]]     <- answer key
gt_stuff_types   boilerplate|end_list|heavy                               <- answer key
split            train
```

**Out, test listing:**

```text
item_id          SYN02621
product_title    Fretline Nova 831 – Black
product_desc     <h2>Fretline Hickory Drum Sticks</h2> <p>Upgrade to 1080p hd webcam the Hickory Drum Sticks
                 from Fretline, ideal for 7-in-1 usb-c hub rock and jazz.</p> …
product_cat      Musical Instruments
listing_date     2025-12-07
gt_junk_spans    [[52, 67, "injected"], [117, 133, "injected"], … 7 spans in total]
gt_stuff_types   heavy|inline
split            test
```

**Impact:** both listings now exist with an answer key. For the train listing, span 1 is the seller's own
company blurb, which is *not* junk, and span 2 is the 49-word keyword list, which is. For the test listing,
21 of its 72 words are junk. The split decides each listing's role from here on: the train listing will be
learnt from, and the test listing will only be predicted. The answer-key columns are never shown to any
model; they are only used for grading.

**Across the data:** 4,000 listings in 12 categories. Stuffing rises from 45% to 75% of listings over
2024–2025. The time-based split gives train 2,800 listings (2024-01-01 → 2025-06-16), val 600 and test
600 (2025-09-11 → 2026-02-17).

---

### Step 1: Measure the stuffing (`scripts/eda.py`)

**In plain words:** Before building anything, we measured how big the problem is. We wrote simple checks for the usual signs of spam: keyword lists, "Tags:" sections, repeated phrases, and words that belong to a different category. About 7 in 10 descriptions fail at least one check. The checks are rough, but they are the starting point for Step 2.

**In:** the Step 0 row: title, description and category. Word-category statistics are learnt from train
titles only.

**Out:** one row of `reports/eda_scores.csv` per listing

```text
                                   train SYN01352      test SYN02621
sig_list_share  (keyword lists)          0.253               0.000
sig_tag_blocks  ("Compatible items:")    1                   0
sig_rep_bigram  (repeated pairs)         0.092               0.070
sig_foreign_share (other-category words) 0.352               0.615
sig_title_desc_sim                       0.074               0.178
sig_tail_sim    (end of desc vs title)   0.000               0.000
stuff_score     (combined)               0.716               0.108
rules that fired (of 5)                  5                   3   (repetition, foreign words, tail)
rule_flag       ("looks stuffed")        True                True
more stuffed than                        85% of listings     54% of listings
```

(`eda.py` only scores train + val. The test listing's values were computed with the same code, to
illustrate. Recomputing the train listing that way reproduces the saved row exactly.)

**Impact:** both listings are flagged, but with very different strength. The train listing's keyword
list trips all five checks. The test listing's keywords are hidden inside sentences, so it looks only
mildly stuffed (stuff_score 0.11 against 0.72). It's flagged mainly because 62% of its known words belong
to other categories. That count includes real product words like `wood`, `weight` and `works`, so it can
detect *that* a listing is stuffed but not reliably *which words* are junk.

**Across the data:** 71% of train + val descriptions are flagged, while the answer key says 57% are
stuffed: precision 0.76, recall 0.94. Foreign share is the best single signal (AUC 0.95).

**Output files:** `reports/eda.md`, `reports/eda_scores.csv`

---

### Step 2: Label words without hand labelling (`scripts/train_tagger.py`, part 1)

**In plain words:** To teach a model to spot spam words, we need examples of words marked "spam" or "real". Marking tens of thousands of words by hand wasn't realistic, so we made the examples automatically, in two ways. We took clean descriptions and inserted spam ourselves, so we know exactly which words are spam. For everything else, we let the rough checks from Step 1 mark the words, and trusted those marks less.

**In:** every train description and its title and category. Each description goes to one of two routes:

- the **cleanest 20%** (560) get keywords inserted by us, three times each, so we know which words are junk
- the **other 80%** (2,240) are labelled by six word-level rules, combined by a label model

**Out, train listing:** a junk (J) / keep (K) label and a training weight for each of its 162 words. It
ranks 2,168th cleanest of 2,800, so the rules label it:

```text
kaimo/K overdrive/K guitar/K effects/K pedal/K upgrade/K to/K the/K overdrive/K guitar/K effects/K pedal/K
from/K kaimo/K ideal/K for/K bass/K product/K details/K controls/K level/K drive/K tone/K power/J 9v/K dc/K
adapter/K bypass/K true/K bypass/K smooth/K amp-like/K overdrive/K from/K clean/K boost/K to/K crunch/K …
this/K overdrive/K guitar/K effects/K pedal/K works/J with/K standard/K 9v/K pedal/K power/J supplies/K
kaimo/K is/K a/K leading/K retailer/K and/K distributor/K in/K musical/K instruments/K … rely/K on/K kaimo/K
compatible/J items/J bluetooth/J speaker/J 4k/J hdmi/J cable/J bluetooth/J 5.3/J wireless/J earbuds/J
laptop/J stand/J smart/J watch/J … tech/J gadgets/J phone/J accessories/J

weights: 0.30 to 0.50 per word   (a weak label counts at most half as much as an inserted-keyword label)
dropped as too uncertain: 0 words
```

How a few of those labels were decided:

| word | rules that fired | p(junk) | label |
| --- | --- | --- | --- |
| `kaimo` | in_title → keep | 0.01 | K |
| `overdrive` | own_category → keep, repeat → junk | 0.20 | K |
| `leading` (company blurb) | none, so the prior applies | 0.20 | K |
| `bluetooth` | tag_block → junk | 0.92 | J |
| `hdmi` | tag_block → junk, foreign → junk | 1.00 | J |

**Out, test listing:** nothing. Labels are only made for train listings.

**Impact:** the train listing becomes a training example for the tagger. Compared with the answer key,
its labels are almost perfect: all 49 junk words are marked J, and only 3 real words are wrongly marked J
(`power` ×2, `works`). The company blurb is correctly kept. The test listing is untouched.

For contrast, here is what the inserted-keyword route produces, for a clean train listing (`SYN00548`):

> Introducing the TonePilot 88-Key Digital ***undated weekly planner*** Piano ***monthly tabs***, built for
> beginner lessons. … Polyphony ***monthly tabs goal***: 128 ***organization*** notes; …

The inserted words (bold italics) are J and every other word is K. The phrases come from train titles of
other categories.

**Across the data:** 1,680 inserted-keyword examples plus 2,240 rule-labelled ones. Rule labels match the
answer key with junk precision 0.90 and recall 0.91.

---

### Step 3: Train the junk tagger (`scripts/train_tagger.py`, part 2)

**In plain words:** We trained a model that reads a description and marks each word as spam or real, a bit like a spell-checker for spam. It removes most of the spam and keeps 96% of the real product words. It isn't perfect, so the later steps are built to cope with its mistakes.

**In:** the Step 2 labels. A DistilBERT tagger, which reads `title [SEP] description`, is trained on them.
A LightGBM tagger is also trained, as a baseline.

**Out, train listing:** a row of `data/products_cleaned.csv`. Train is split in two halves, and each half
is scored by a tagger trained only on the *other* half, so this listing is scored by a tagger that never
saw it:

```text
word_p_junk        kaimo 0.00 · overdrive 0.03 · guitar 0.01 · effects 0.03 · pedal 0.05 · … · drive 0.62
                   · clean 0.64 · works 0.82 · power 0.81 / 0.80 · … · rely 0.00 · on 0.00 · kaimo 0.00 ·
                   compatible 0.91 · items 0.92 · bluetooth 0.99 · speaker 0.98 · 4k 0.99 · …
pred_junk_ratio    0.333   (54 of 162 words at p(junk) ≥ 0.5)
product_desc_clean Kaimo Overdrive Guitar Effects Pedal Upgrade to the Overdrive Guitar Effects Pedal from
                   Kaimo, ideal for bass. Product Details: Controls: level tone: 9V DC adapter Bypass: true
                   bypass Smooth, amp-like overdrive from boost to crunch. True bypass preserves your tone.
                   Perfect for pedalboards, this overdrive guitar effects pedal with standard 9V pedal
                   supplies. Kaimo is a leading retailer and distributor in musical instruments. … millions
                   of customers rely on Kaimo.
```

**Out, test listing:** p(junk) per word from the tagger trained on all of train. It isn't saved to a
file; Steps 4–5 and `predict.py` compute it when needed.

```text
word_p_junk        fretline 0.00 · hickory 0.01 · drum 0.00 · sticks 0.00 · upgrade 0.00 · to 0.00 ·
                   1080p 0.75 · hd 0.99 · webcam 0.96 · the 0.00 · … · 7-in-1 0.75 · usb-c 0.97 · hub 0.52 ·
                   … · wood 0.88 · … · bluetooth 0.03 · speaker 0.02 · … · hdmi 0.94 · cable 0.03 · …
junk ratio         0.264   (19 of 72 words)
cleaned            Fretline Hickory Drum Sticks Upgrade to the Hickory Drum Sticks from Fretline, ideal for
                   rock and jazz. Product Details: Size: 5A: American hickory Tip: Pairs matched bluetooth
                   speaker for gaming headset and to pitch. 4k cable Balanced for control. Perfect for
                   practice pads, this hickory drum sticks with acoustic and electronic drum kits.
```

**Impact:** both descriptions lose most of their junk.

| | train `SYN01352` | test `SYN02621` |
| --- | --- | --- |
| junk words removed | 49 of 49 | 14 of 21 (missed: bluetooth speaker, gaming headset, to, 4k, cable) |
| real words wrongly removed | 5 (drive, clean, works, power ×2) | 5 (wood ×2, weight ×2, works) |
| company blurb (55 words) | all kept ✓ | n/a |

The test listing is harder, and the tagger choice matters there. On the same listing the weak rules
would find 9 of 21 junk words (wrongly removing 7 real words), and LightGBM finds 12 (wrongly removing 13,
including "hickory drum sticks" three times). The tagger isn't perfect, so the classifier in Step 4 is
trained on **this tagger output**, mistakes included, and never on perfectly clean text.

**Across val:** junk F1 0.915, and 96.0% of real product words survive cleaning (target ≥ 95%).

**Output files:** `artifacts/tagger/bert/`, `artifacts/tagger/lgbm.txt`, `data/products_cleaned.csv`,
`reports/tagger.md`

---

### Step 4: Does cleaning actually help classification? (`scripts/run_comparison.py`)

**In plain words:** This is the key experiment: does removing spam help us predict the right category? We built four versions of the category predictor that differ only in how they treat the description, and tested them on the newest listings. The version that uses the spam remover is right 96.8% of the time, against 92.5% when the spam is left in. That's fewer than half the mistakes.

**In:** the title, the description and the Step 3 p(junk) for every word. Four setups turn these into a
vector of numbers for the same classifier (an MLP), using the same frozen embedding model
(`Qwen3-Embedding-0.6B`):

| setup | description handling |
| --- | --- |
| A | ignored: title only |
| B | the raw description, junk included |
| C | 16-word chunks kept only if they resemble the title (cosine ≥ 0.3) |
| D | 16-word chunks with junk words removed, each weighted by 1 − p(junk), plus junk_ratio and similarity |

**Out, train listing:** two training rows. Shown here is setup D's input. The label is Musical
Instruments for both.

```text
row 1: SYN01352
  title embedding           [-0.034, 0.026, -0.016, -0.064, …]          1,024 numbers
  description chunks after junk removal, and their weights:
     0.99  "Kaimo Overdrive Guitar Effects Pedal Upgrade to the Overdrive Guitar Effects Pedal from Kaimo ideal for"
     0.85  "bass Product Details Controls level tone 9V DC adapter Bypass true bypass Smooth amp-like"
     0.93  "overdrive from boost to crunch True bypass preserves your tone Perfect for pedalboards this overdrive"
     0.89  "guitar effects pedal with standard 9V pedal supplies Kaimo is a leading retailer and"
     1.00  "distributor in musical instruments We are committed to first-class products and outstanding …"
     1.00  "incredible value Our rapidly expanding product line includes Concert Ukulele Beginner Kit …"
     1.00  "Hickory Drum Sticks and more With over 35 years of experience millions of customers rely on"
     0.08  "Kaimo"            <- the rest of this chunk was the start of the keyword list
     0.01  ""               <- keyword list: every word removed
     0.00  ""
     0.00  ""
  description embedding     [0.036, 0.005, -0.015, -0.041, …]           1,024 numbers (weighted mean of chunks)
  junk_ratio 0.333 · title–desc similarity 0.648 · has_desc 1              3 numbers
                                                                          = 2,051 numbers in total

row 2: SYN01352#pad   (extra training copy)
  description + "Also great for: bulbs h11 | 1996-2005 toyota rav4 | front brake pads | tire inflator | …"
  then the description was blanked for this copy  ->  has_desc 0, description part all zeros, title only
```

**Out, test listing:** setup D's input vector, and what each setup predicts (seed 42):

```text
SYN02621
  title embedding           [0.064, 0.036, -0.013, -0.014, …]
  description chunks after junk removal, and their weights:
     0.83  "Fretline Hickory Drum Sticks Upgrade to the Hickory Drum Sticks from Fretline ideal"
     0.71  "for rock and jazz Product Details Size 5A American hickory Tip"
     0.70  "Pairs matched bluetooth speaker for gaming headset and to pitch 4k"
     0.73  "cable Balanced for control Perfect for practice pads this hickory drum"
     0.88  "sticks with acoustic and electronic drum kits"
  description embedding     [0.033, 0.001, -0.016, -0.040, …]
  junk_ratio 0.264 · title–desc similarity 0.669 · has_desc 1
```

| setup | prediction for `SYN02621` |
| --- | --- |
| A, title only | Musical Instruments **0.27**: nearly a guess, only the brand `fretline` is a clue |
| B, raw description | Musical Instruments **0.62**, Electronics 0.11 |
| C, title-filtered | Musical Instruments **0.94**. All 5 chunks resemble the title, so nothing is filtered. |
| **D, junk-weighted** | Musical Instruments **0.93** |

**Impact:**

- **Train listing.** The model learns from a version of it whose keyword list has been removed. Chunks
  that held junk get weight ~0. The extra copy teaches it two more things: listings can carry even more
  stuffing (here Automotive phrases), and sometimes the description is missing altogether.
- **Test listing.** The leftover junk ("bluetooth speaker", "gaming headset") sits in a chunk weighted
  0.70, so it counts less. All four setups get this listing right, but the description makes the model far
  more confident than the title alone (0.27 → 0.93). In the 600 test listings, 18 are cases where B and C
  are wrong and D is right.

**Across test** (mean of 3 seeds):

| setup | all | clean | light stuffing | heavy stuffing |
| --- | --- | --- | --- | --- |
| A) title only | 0.799 | 0.785 | 0.760 | 0.818 |
| B) + raw description | 0.925 | 0.928 | 0.923 | 0.924 |
| C) + title-filtered description | 0.924 | 0.942 | 0.926 | 0.915 |
| **D) + junk-weighted description** | **0.968** | **0.977** | **0.949** | **0.970** |

D beats B by +4.3 points (95% paired-bootstrap CI +2.8 to +6.0), which cuts the error rate from 7.5% to 3.2%.

**Output files:** `reports/comparison.md`, `reports/comparison_metrics.json`

---

### Step 5: Production model, one-big-model check, and when to ask a human

**In plain words:** We trained the final model and answered two practical questions. First, would one big off-the-shelf model do just as well? No: ours is more accurate (96.8% vs 92.8%), although it takes 57 ms per listing instead of 21 ms. Second, when should a person double-check? The model reports how sure it is, and when it's unsure the listing goes to a person. About 2 in 100 listings go to review, and the ones the model handles alone are 98.5% correct.

**In:**

- `scripts/train_classifier.py` trains the production setup-D model on the Step 4 training rows, using val
  to decide when to stop, and saves `artifacts/classifier/D_mlp.pt`.
- `scripts/run_stretch.py` trains a cross-encoder, one DistilBERT model fine-tuned end to end on raw
  `title [SEP] description` with no tagger, for comparison. It then picks the review cutoff τ: the lowest
  confidence at which the automatically accepted val listings are ≥ 99% correct. That gives **τ = 0.334**,
  saved to `artifacts/classifier/routing.json`.

**Out, train listing:** the production model trained on it. Asked about it afterwards (a sanity check
only, since it has seen this listing):

```text
production model D   {"product_cat": "Musical Instruments", "confidence": 0.9904, "junk_ratio": 0.321, "needs_review": false}
cross-encoder        Musical Instruments 0.97
```

**Out, test listing:**

```text
production model D   {"product_cat": "Musical Instruments", "confidence": 0.9026, "junk_ratio": 0.2639, "needs_review": false}
                     0.90 >= τ 0.334  ->  accepted automatically
cross-encoder        Musical Instruments 0.96
```

**Impact:** the test listing gets its final answer, **Musical Instruments, accepted without human
review** ✓. Both models get it right. Where they differ is in harder cases, and the routing exists for
those. Test listing `SYN03169` is a smartwatch (true category **Electronics**) stuffed with office and tools
keywords:

```text
cleaned by the tagger  …Introducing the Nexvio Smart Watch Fitness Tracker, built for sleep monitoring. … Tracks
                       heart rate, sleep and oxygen around the clock. …   (all 27 junk words removed, plus 2 real ones)
production model D     {"product_cat": "Health & Household", "confidence": 0.298, "needs_review": true}
                       0.30 < τ 0.334  ->  sent to a person
cross-encoder          Electronics 0.46
```

A watch that tracks heart rate and sleep reads like a health product. Our model gets it wrong, but it is
unsure, so a person checks it. The cross-encoder happens to get this one right. Across all of test,
though, it makes more than twice as many mistakes.

**Across test:** D 0.968 vs cross-encoder 0.928 accuracy. With routing, 98.3% of listings are accepted
automatically at 98.5% accuracy, and 1.7% go to review:

![Coverage vs accuracy](reports/coverage_accuracy.png)

**Output files:** `artifacts/classifier/D_mlp.pt`, `artifacts/classifier/routing.json`, `reports/stretch.md`

---

### Using the model on new listings (`scripts/predict.py`)

**In plain words:** Give it a product title and description. It returns the category, how confident it is, a cleaned-up description, and a flag that says whether a person should check the answer.

Everything from Steps 3–5 is packaged in `pipeline.Predictor`:

```mermaid
flowchart LR
    T["product_title"] --> E1["Qwen3 embedding<br/>(frozen)"]
    D["product_desc<br/>(HTML)"] --> TG["Junk tagger<br/>DistilBERT, reads title + desc<br/>p(junk) per word"]
    T --> TG
    TG --> CH["16-word chunks<br/>drop words with p(junk) ≥ 0.5<br/>weight chunk by mean(1 − p)"]
    CH --> E2["Qwen3 embedding<br/>weighted pool"]
    TG --> JR["junk_ratio"]
    E1 --> V["feature vector<br/>[title, desc, junk_ratio,<br/>title–desc cosine, has_desc]"]
    E2 --> V
    JR --> V
    V --> M["MLP"] --> O["product_cat + confidence"]
    O --> R{"confidence ≥ τ (0.334)?"}
    R -- yes --> A["auto-accept"]
    R -- no --> H["needs_review"]
```

```powershell
uv run python scripts/predict.py --title "Fretline Nova 831 – Black" --desc "<h2>Fretline Hickory Drum Sticks</h2> ..."
```

```json
{"product_cat": "Musical Instruments", "confidence": 0.9026, "junk_ratio": 0.2639, "needs_review": false,
 "product_desc_clean": "Fretline Hickory Drum Sticks Upgrade to the Hickory Drum Sticks from Fretline, ...",
 "word_p_junk": [["fretline", 0.0], ["hickory", 0.005], ["drum", 0.0], ["sticks", 0.0], ["upgrade", 0.0], ["to", 0.003], ["1080p", 0.745], ...]}
```

For a CSV: `--input new_items.csv --output predictions.csv`.

**Retraining on real data.** Point `data.path` and the column names in `configs/default.yaml` at your
file; categories are taken from the data, so any number and any names work. Real data has no
`gt_junk_spans` / `gt_stuff_types` answer key: the scripts detect that, still train everything, and
skip only the answer-key scoring (tagger precision/recall, weak-label quality, per-stuffing-level
accuracy, which show as n/a or NaN). Without a listing date, set `data.timestamp_col: null` for a
stratified random split.

Full details for each step: `reports/eda.md`, `reports/tagger.md`, `reports/comparison.md`, `reports/stretch.md`.

## Layout

```text
configs/default.yaml          single config: column names, split, seeds, thresholds
data/products.csv             synthetic catalog (4000 rows, 12 categories, 74 products, competing-category stuffing)
data/splits.csv               train/val/test assignment (time-based on listing_date)
scripts/generate_synthetic.py builds the synthetic catalog with ground-truth junk spans
scripts/eda.py                Step 1: profiling + stuffing estimate -> reports/eda.md
scripts/train_tagger.py       Steps 2-3: junk labels, LightGBM + DistilBERT taggers -> reports/tagger.md
scripts/run_comparison.py     Step 4: A/B/C/D classifier comparison -> reports/comparison.md
scripts/train_classifier.py   trains the production setup-D model -> artifacts/classifier/D_mlp.pt
scripts/run_stretch.py        Step 5: cross-encoder vs D + confidence routing -> reports/stretch.md
scripts/predict.py            title + desc -> product_cat, confidence, cleaned desc, per-word p(junk), needs_review
data/products_cleaned.csv     train+val with product_desc_clean, pred_junk_ratio, per-word p(junk)
artifacts/tagger/             saved taggers (lgbm.txt, bert/)
artifacts/classifier/          D_mlp.pt (production model), routing.json (review cutoff tau); artifacts/emb_cache/ caches Qwen3 embeddings
src/                          config.py data.py text.py features.py weak_labels.py tagger.py embed.py classifier.py evaluate.py
                              pipeline.py (shared items/features + Predictor) cross_encoder.py
tests/                        pytest unit tests (run: python -m pytest)
reports/                      eda.md, eda_scores.csv, eda_metrics.json (config + metrics snapshot)
```

## Environment

`uv` project (`pyproject.toml` + `uv.lock`, CUDA 12.8 PyTorch). The environment lives outside OneDrive
so the ~5 GB of packages are not synced:

```powershell
$env:UV_PROJECT_ENVIRONMENT = "$HOME\.venvs\asincat"
uv sync
```

Embedding model: `Qwen/Qwen3-Embedding-0.6B`, cached in `~/.cache/huggingface`. The saved HF token on
this machine is expired; set `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` (public model) or refresh the token.

**GPU first, CPU fallback.** Every script picks its device through `config.get_device()`. It uses the CUDA
GPU when PyTorch can see one (and prints `[device] using GPU: …`). Otherwise it falls back to CPU with a
warning, which works but is much slower. The LightGBM baseline tagger also tries the GPU first. The PyPI
LightGBM wheel is CPU-only, so it falls back to CPU unless LightGBM is built with `-DUSE_GPU=1`. LightGBM
prints a `[Fatal] GPU Tree Learner was not enabled` line during that check, which can be ignored.

## Run

Trained models (`artifacts/`) are not stored in git, because the BERT tagger alone is 265 MB. A fresh clone
has the data and reports but no models. Run the scripts below in order to rebuild them before using
`predict.py`.

```powershell
uv run python scripts/generate_synthetic.py
uv run python scripts/eda.py
uv run python scripts/train_tagger.py
uv run python scripts/run_comparison.py
uv run python scripts/train_classifier.py
uv run python scripts/run_stretch.py
uv run python scripts/predict.py --title "..." --desc "<p>...</p>"
uv run python scripts/predict.py --input new_items.csv --output predictions.csv
uv run python -m pytest
```

## Synthetic data

The columns are `item_id, product_title, product_desc, product_cat, listing_date`, plus two
ground-truth columns that are **never model inputs**:

- `gt_junk_spans`: JSON `[start, end, kind]` char spans in `product_desc`. `kind` is
  `injected` (cross-category keywords), `gift` (generic gift or audience spam) or `boilerplate`
  (same-category seller blurb).
- `gt_stuff_types`: the stuffing styles used: `end_list`, `tags`, `inline`,
  `category_claim`, `repeat`, `gift`, `boilerplate`, plus `heavy` for the intensity tier.

Stuffing grows from 45% to 75% of listings (half of them heavy: 25-50 keywords). 80% of stuffers copy
terms from the product's competing categories (kitchen vs tools, beauty vs health, ...), including
category-level claims ("Best seller in Kitchen Essentials: ..."). The rest copy that quarter's
"trending" categories, and stuffing rises over 2024–2025, so later periods drift. Hard negatives are included on purpose: legitimate
cross-category mentions, OS and spec lists, and fitment year runs.
