# Context examples for test datasets

Ready-to-paste **business context** blurbs for the three sample datasets used when
testing the pipeline (CLI `--context` / `--target`, or the web app's context box and
target selector).

The context blurb drives the plain-language opener on the **Business Insights** tab
(and switches to a client-facing framing when it names an external company). Every
blurb below is grounded in the actual contents of the file — date range, segment
counts, and known data-quality quirks — so the generated opener lines up with the data.

> The dataset CSVs live under `data/` (gitignored). This file is just the reference
> text to paste as context.

---

## 1. Online Retail II — `online_retail_ii_sample.csv`

- **Target column:** `Price`
- **Shape:** ~40,000 line items · Dec 2009 – Dec 2011 · 41 shipping countries · 4,409 customers
- **Quirks:** cancellations appear as negative `Quantity` (~871 rows); guest checkouts have no `Customer ID` (~9,200 rows)

**Context (internal):**

```
Transaction-level sales for a UK-based online gift and homeware retailer, spanning
Dec 2009 to Dec 2011. Each row is a line item on an invoice — product, quantity,
unit price, customer, and country. The business ships to 41 countries but is heavily
UK-concentrated, with a long tail of European and wholesale buyers. Note the data
includes cancellations (negative quantities) and guest checkouts with no customer ID.
We want to understand what drives order value and which markets and products carry
revenue.
```

**Context (client-framed):**

```
Prepared for the leadership team at a UK online gifts-and-homeware retailer reviewing
two years of e-commerce sales (2009–2011) across 41 shipping destinations. They want
a plain-language read on revenue concentration, seasonality, and their most valuable
customer segments ahead of a market-expansion decision.
```

---

## 2. Craigslist Used Cars — `craigslist_used_cars_sample.csv`

- **Target column:** `price`
- **Shape:** ~40,000 listings · 13 US states · 41 manufacturers · model years through 2022
- **Quirks:** `condition` missing on ~40% of rows (~15,600); ~3,200 placeholder `$0` prices; patchy odometer readings

**Context (internal):**

```
Used-car listings scraped from Craigslist across 13 US states, covering 41
manufacturers and model years from vintage through 2022. Each row is one for-sale
vehicle: asking price, make/model, mileage, condition, fuel, drivetrain, and location.
The data is messy and user-entered — many listings have no condition rating, some
prices are placeholder $0 or clearly unrealistic, and odometer readings are patchy.
We want to understand what drives asking price across make, age, mileage, and region.
```

**Context (client-framed):**

```
Prepared for a used-vehicle marketplace operator analyzing ~40,000 live Craigslist
listings across 13 states to benchmark asking prices. They want to know which factors
— brand, model year, mileage, condition — most move price, and how pricing varies by
region, to sharpen their own valuation guidance.
```

---

## 3. Melbourne Housing — `melbourne_housing_raw.csv`

- **Target column:** `Price`
- **Shape:** ~34,800 sales · Jan 2016 – Mar 2018 · 351 suburbs across 8 regions · house/unit/townhouse
- **Quirks:** `Price` missing on ~7,600 rows (drop out of modeling); `BuildingArea` and `YearBuilt` frequently blank

**Context (internal):**

```
Residential property sales across metropolitan Melbourne, Australia, from early 2016
to March 2018. Each row is a listing: suburb, property type (house/unit/townhouse),
rooms, land and building size, distance to the CBD, council area, and sale price.
Covers 351 suburbs across eight regions. The raw export is incomplete — sale price is
missing on a large share of records, and building area and year-built are frequently
blank. We want to understand what drives sale price across location, size, and property
type.
```

**Context (client-framed):**

```
Prepared for a Melbourne real-estate agency reviewing two years of metro-area sales
(2016–2018) across 351 suburbs. They want a stakeholder-friendly summary of what most
influences sale price — location, property type, and size — to guide sellers on
realistic expectations and highlight the strongest-performing regions.
```

---

### How to use

- Paste a **context** blurb into the web app's context box (or pass via CLI `--context`)
  and set the **target column** as noted above.
- Use the **internal** variant to see the "what this data is about" opener; use the
  **client-framed** variant to see the client-facing business framing engage — a quick
  way to demo both opener modes.
