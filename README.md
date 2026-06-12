# Competitive Analysis of the Entry-Level Luxury Car Market

A text-mining study of ~10,000 Edmunds forum posts that reconstructs the entry-level luxury sedan
competitive landscape from how real buyers actually talk: which brands compete, what people care
about, and which brand they most want to own.

**Course:** Analytics for Unstructured Data (MSBA) · Group Project #1
**Team:** Sreejony Sengupta, Shahmir Javed, Rizvee Ahmed, Nathan Arimilli, Brendan Hendricks, Pranit Yadav

---

## Problem

Acting as analytics consultants for J.D. Power, the brief was to run a competitive analysis of the U.S.
entry-level luxury car market using *social-media conversation rather than survey or sales data*. We
scraped the Edmunds **Entry-Level Luxury Performance Sedans** forum and mined the posts to answer:
which brands really compete, which brands are discussed together, which product attributes drive the
conversation, and which brand is the most aspirational. (Per the brief, sentiment is assumed uniformly
positive, so no sentiment model is built.)

## Data

- **Source:** Edmunds *Entry-Level Luxury Performance Sedans* discussion forum.
- **Size:** 10,000 scraped posts (**9,977** after dropping empties), **March 2002 to September 2007**.
- **Fields:** `userid`, `date`, `message` (only `message` is analysed).
- Block quotes are stripped during scraping, so a quoted post is counted once, for its original author
  only, never again for everyone who replies to it.

## Approach

1. **Scraper** (Selenium + BeautifulSoup) that pages the forum and removes `<blockquote>` elements to
   prevent double-counting.
2. **Zipf's law** test: regress `log(frequency)` on `log(rank)` over all word types (stopwords kept).
3. **Brand frequency** with a whole-token brand recogniser that maps names *and* era-appropriate model
   codes (e.g. `g35`→Infiniti, `is300`→Lexus, `e46`→BMW, `cts`→Cadillac, `tl`→Acura) to brands, counting
   each brand at most once per post. Only unambiguous (digit-bearing) model codes are used, so common
   words like *"is"* are never mistaken for a model.
4. **Lift analysis** of pairwise brand co-occurrence, `P(A,B)/(P(A)P(B))`.
5. **MDS** to draw a 2-D brand map from `1/lift` distances.
6. **Attribute analysis** using attribute lexicons (performance, value, styling, luxury, comfort, and
   so on) plus attribute-to-brand lift.
7. **Aspirational brand** measured as the lift between ownership-desire language (*want, dream, wish,
   lust*) and each brand.

## Key results

| | Finding |
|---|---|
| **Zipf's law** | Strongly Zipf-like: log-log **R² = 0.98**, estimated exponent **s ≈ 1.46**. The *strict* unit-slope form is rejected (t ≈ −354 over 27,650 word types), a close power-law approximation rather than an exact 1/rank fit. |
| **Top 10 brands** | BMW (36.2%), Acura (20.3%), Infiniti (18.4%), Lexus (14.8%), Cadillac (10.7%), Audi (9.4%), Honda (6.1%), Mercedes-Benz (5.5%), Toyota (4.3%), Nissan (4.2%). |
| **Strongest brand lifts** | Mainstream cluster Honda-Toyota (6.84), Toyota-Nissan (5.45); top luxury pair **Audi-Mercedes-Benz (3.02)**, then Mercedes-Lexus (2.33). |
| **Brand map (MDS)** | Four neighbourhoods: mainstream Japanese · established luxury (BMW/Mercedes/Lexus/Audi) · Acura-Infiniti sport-luxury · Cadillac alone. (stress-1 ≈ 0.19) |
| **Top 5 attributes** | Performance (37.4%), Price/Value (28.1%), Styling (15.5%), Luxury (14.1%), Comfort (12.7%). **Lexus** owns luxury and comfort; **Cadillac** owns styling; performance is undifferentiated table-stakes. |
| **Most aspirational** | **Audi**, with the highest ownership-desire lift (1.58) among robust-sample luxury brands; discussed less than BMW or Acura yet wanted more. |

![MDS brand map](output/taskD_mds_map.png)

## Repository structure

```
.
├── data/      edmunds_forum_posts.csv (10k posts) · car_models_and_brands.csv
├── code/      Group_Project_1_Unstructured_Data.ipynb · edmunds_analysis.py
├── output/    figures (Zipf, MDS) + result tables (brand freq, lift matrix, attributes)
├── report/    assignment brief (.docx) + course guidelines (.pptx)
└── README.md
```

The Jupyter notebook is the main deliverable: it contains the scraper, every task's code, the figures,
and the written answers. `edmunds_analysis.py` is the same pipeline as a single runnable script.

## Reproduce it

```bash
# Python 3.11+; install dependencies
pip install pandas numpy scipy scikit-learn matplotlib nltk
python -c "import nltk; nltk.download('stopwords')"

# Option A: run the whole pipeline (writes all figures/tables to output/)
cd code && python edmunds_analysis.py

# Option B: run the notebook end-to-end
cd code && jupyter nbconvert --to notebook --execute --inplace Group_Project_1_Unstructured_Data.ipynb
```

The notebook's scraper is guarded by `RUN_SCRAPER = False`; the analysis runs on the saved CSV, so no
browser or network access is needed. Results are deterministic (fixed MDS seed).

## Honest caveats

- **One forum, one era.** Findings describe the Edmunds enthusiast community in 2002 to 2007, not the
  whole car market or today's lineup. Forum posters skew toward engaged enthusiasts.
- **Lift and base rates.** Very high-volume brands such as BMW show lift pulled toward 1 simply because
  they appear everywhere; that is a property of lift, and it is noted where it matters. Attribute-to-brand
  lifts are reported only for the five highest-volume brands, where the estimates are stable.
- **Aspiration is lexicon-based and the top margins are narrow.** "Desire" is measured from a keyword
  lexicon; Audi leads, but Mercedes-Benz and Lexus are close behind. The robust takeaway is that the
  design-led premium brands lead on desire, with Audi at the front.
- **Brand recognition is high-precision, not exhaustive.** The recogniser favours avoiding false
  positives over catching every slang reference, so brand counts are conservative.
