# Lab 02: AI in Everyday Challenges — FoodLoop

## 1. Laboratory Session

- **Module:** PUSL3205 Large Language Models and Generative AI
- **Laboratory:** Lab 02 – AI in Everyday Challenges (group activity)
- **Group:** Group 3 – The Food Waster
- **Product:** FoodLoop, a personal food-management app with a surplus-food marketplace for students
- **LLM used as the product-development partner:** ChatGPT
- **My contribution:** Shaping the product concept and feature list with ChatGPT
- **Deliverables:**
  - Interactive prototype: [prototype/index.html](./prototype/index.html) ([prototype notes](./prototype/README.md))
  - Group presentation: [FoodLoop_presentation_2-4_min.pptx](./presentation/FoodLoop_presentation_2-4_min.pptx)
  - Screenshots: [screenshots/](./screenshots/)

## 2. Objective

This lab applies LLMs to an everyday challenge faced by students. The aim is to build critical thinking, problem solving and creativity while learning how to apply AI in a real-world situation. Each group uses an LLM as its product-development partner to create a product concept, name, key features, target user and visual prototype or mock-up. The group then presents the problem, the product, the development process and how LLMs were used in 2–3 minutes.

## 3. Tasks and Implementation

### 3.1 Lab Sheet Requirements and Where They Are Met

| Lab sheet requirement | FoodLoop deliverable | Section |
|---|---|---|
| Use an LLM as the product-development partner | ChatGPT for features and design, prototype code and the presentation | 3.3 |
| Product concept | One food record (bought, used, wasted) drives reminders, recipes, purchase advice and surplus sharing | 3.4 |
| Product name | FoodLoop | 3.4 |
| Key features | Eight features, each marked as built or proposed | 3.5 |
| Target user | University students who manage their own food, and students looking for affordable food | 3.2 |
| Visual prototype / mock-up | Interactive mobile-first web app, [prototype/index.html](./prototype/index.html) | 3.6, 4 |
| Final presentation (2–3 minutes) | Five-slide group deck with speaker notes | 3.7 |

### 3.2 The Challenge and Target Users

The Group 3 brief, **"The Food Waster"**: students often buy more food than they can eat, forget food they have stored, or throw away leftovers because they don't know what to do with them. At the same time, other students may be looking for affordable food. The task was to design a product or service that reduces unnecessary food waste.

The brief has two sides, and FoodLoop serves both:

- **Primary users:** university students who buy and store their own food, often in shared accommodation, and lose track of what they have.
- **Secondary users:** students looking for affordable food, who can collect surplus that others list.

Outside the university, the same app would suit individuals and households.

### 3.3 Development Process and How ChatGPT Was Used

The group worked from the brief to the FoodLoop idea and name, then used ChatGPT at three stages:

```mermaid
flowchart LR
  A[Brief: The Food Waster] --> B[Group: FoodLoop idea and name]
  B --> C[ChatGPT: features, architecture,<br/>data tables, AI roles]
  C --> D[Group: decide what to build<br/>and what to only propose]
  D --> E[ChatGPT: prototype code]
  E --> F[Testing and fixes]
  F --> G[ChatGPT: slides and<br/>speaker notes]
  G --> H[Group presentation]
```

| Stage | What ChatGPT helped produce | What the group decided |
|---|---|---|
| **Features and design** | The feature list, the six-part system architecture, the five data tables, the four AI/ML roles and the banana worked example | Keep one food record at the centre of the design, and add a marketplace to answer the "affordable food" half of the brief |
| **Prototype code** | The single-file HTML, CSS and JavaScript prototype | Keep it front-end only, and stand in for each AI part with something that can be demonstrated honestly (Section 3.5) |
| **Presentation** | Slide content and speaker notes for the five slides | Delivered the presentation as a group |

**My part:** I worked on the features and design stage: prompting ChatGPT, then shaping its suggestions into the final concept and feature list.

**Prompt records:** The group's ChatGPT conversations were not saved with the group files, so this section describes each stage instead of quoting prompts.

### 3.4 Product Concept: FoodLoop

FoodLoop keeps one record for each food item: how much was bought, how much was used and how much was wasted. That history drives four jobs:

1. Remind the user about food that is near its best-before date.
2. Suggest recipes that use food already in the inventory.
3. Recommend a better quantity for the next purchase.
4. Let the user list suitable surplus food for sharing or affordable sale.

Every action adds data for the next recommendation, so the presentation shows the product as a loop:

```mermaid
flowchart LR
  P[Purchase] --> I[Inventory] --> U[Usage / waste] --> A[AI / ML] --> R[Recommendation] --> X[User action] --> N[New data] --> I
  U -. surplus .-> M[Surplus marketplace]
```

**System architecture (slide 3):**

| Component | Role |
|---|---|
| Mobile app | Photo, barcode or manual entry; usage and waste recording |
| Food inventory | Item, quantity, purchase date, expiry, used, remaining, wasted |
| AI / ML | Food recognition, waste prediction, LLM recipe assistant |
| Services | Reminder engine and notifications, recommendation engine |
| User outputs | Reminders, recipes, purchase recommendations, waste dashboard |
| Surplus marketplace | Listings of suitable excess food, affordable prices, buyer discovery |

**Proposed AI roles (slide 4):**

| Component | Job in FoodLoop |
|---|---|
| Food recognition (photo, OCR, barcode) | Identify items when they are added |
| Random Forest Regressor | Predict expected waste from the user's purchase, usage and waste history |
| Recommendation engine | Turn predicted waste into a suggested quantity for the next purchase |
| LLM recipe assistant | Suggest recipes from food already on hand |

**Worked example:** a user buys 10 bananas, uses 6 and wastes 4. If that keeps happening, the model learns the pattern and FoodLoop suggests buying 6–7 next time.

**Core data tables (slide 5):** `Users`, `Food_Items` (item, quantity bought, purchase and expiry dates), `Food_Usage` (quantity used, date), `Food_Waste` (quantity wasted, reason, date) and `Marketplace` (seller, quantity, price, condition, status).

### 3.5 Key Features: Built vs. Proposed

| Feature | In the prototype | Proposed, not built |
|---|---|---|
| **Add food** | Take or choose a photo (stored as a 480 px JPEG), and type the name, quantity, unit, category, purchase date and optional best-before date | Automatic recognition from a photo, OCR or barcode |
| **Inventory** | Search, category filters, and "Use in N days" or "Past date" badges | — |
| **Usage and waste tracking** | Log an amount used or wasted with an optional note; the remaining amount updates, and the purchase cycle closes when the item runs out | — |
| **Reminders** | Food due within two days is listed under Reminders and flagged by a dot on the bell icon; "Enable browser alerts" shows a notification while the app is open | Scheduled push notifications while the app is closed |
| **Recipe ideas** | Five built-in recipes; each appears when all of its key ingredients are in the inventory | LLM recipe assistant |
| **Next-shop advice** | A rule over finished purchase cycles: average bought minus average wasted, with about 10% added for the upper end of the range | Random Forest Regressor waste prediction |
| **Surplus marketplace** | List food from the inventory (free or Rs. 100–300, condition, best-before date, pickup note), request sample listings, mark a listing collected or unlist it | Accounts, a shared backend, buyer–seller messaging, food-safety checks |
| **Export** | Download the food log as `foodloop-food-log.csv` (type, food, quantity, date, note) | Cloud sync across devices |

### 3.6 Prototype Implementation

- **One self-contained file:** [prototype/index.html](./prototype/index.html), about 38 KB of HTML, CSS and plain JavaScript, with no libraries and no build step.
- **Mobile-first layout:** at most 520 px wide, with a five-tab bottom bar (Home, Food, Recipes, Share, Insights). Reminders open from the bell icon.
- **Storage:** data is saved in the browser's `localStorage` under the key `foodloop-local-v1`. Text typed by the user is HTML-escaped before it is displayed.
- **Sample data:** five items (apples, bananas, bread, milk, spinach), one finished banana purchase cycle (10 bought, 6 used, 4 wasted) and two sample community listings. **Reset demo data** on the Insights screen restores them.

To run it, from this folder:

```powershell
# Option 1: open the file in a browser
start .\prototype\index.html

# Option 2: serve it on localhost, which the prototype notes recommend for the camera and browser alerts
cd prototype
python -m http.server 8000            # then open http://localhost:8000
```

### 3.7 Final Presentation

[FoodLoop_presentation_2-4_min.pptx](./presentation/FoodLoop_presentation_2-4_min.pptx) has five slides, each with speaker notes:

| Slide | Title | Content |
|---|---|---|
| 1 | FoodLoop: personal food management | The problem (food bought, forgotten and wasted) and FoodLoop as AI-powered food tracking with a surplus marketplace |
| 2 | One food record supports the whole routine | Record (photo, barcode or manual entry) and Track (mark amounts used or wasted), with reminders and recipes |
| 3 | System architecture | The six components and the purchase → inventory → usage/waste → AI/ML → recommendation → user action → new data loop |
| 4 | AI turns food history into a better next purchase | The banana learning cycle and the four model roles |
| 5 | A marketplace gives suitable surplus another route | Surplus listings, expiry and food-safety controls, and the five core data tables |

## 4. Results and Evidence

### 4.1 Deliverables

| Artifact | Path | Description |
|---|---|---|
| Prototype | [prototype/index.html](./prototype/index.html) | Interactive FoodLoop web app |
| Prototype notes | [prototype/README.md](./prototype/README.md) | What the prototype includes and what is not connected |
| Presentation | [FoodLoop_presentation_2-4_min.pptx](./presentation/FoodLoop_presentation_2-4_min.pptx) | Five-slide group deck with speaker notes |
| Screenshots | [screenshots/](./screenshots/) | Ten screenshots of the prototype and its notes |

The screenshots were taken on 30 November 2026 with the sample data, so dates such as "Best before Dec 2" are relative to that day. They are full-page captures, so on longer screens the fixed bottom navigation bar appears part-way down the page.

### 4.2 Recording and Tracking Food

<img src="./screenshots/01-home.png" alt="FoodLoop home screen" width="360">

*Figure 1: The Home screen with the sample data: 5 items in the inventory, 3 to use soon and 0 units wasted. Bananas and bread lead the "Use these soon" list, and the dot on the bell marks pending reminders.*

<img src="./screenshots/03-add-food.png" alt="Add food dialog" width="520">

*Figure 2: The Add food dialog. A photo can be taken or chosen from the gallery, but the details are typed in, because image recognition is not connected (the dialog says so).*

<img src="./screenshots/02-inventory.png" alt="Food inventory" width="360">

*Figure 3: The inventory, with search, category filters and Used / Waste buttons on each item. Bananas and spinach carry "Use in 2 days" badges.*

<img src="./screenshots/07-reminders.png" alt="Reminders screen" width="360">

*Figure 4: Reminders, opened from the bell. After some items were logged as used or wasted, only the bananas are due within two days. Browser alerts can be shown while the app is open but cannot be scheduled for when it is closed.*

<img src="./screenshots/09-prototype-overview.png" alt="Home screen after logging" width="360">

*Figure 5: The Home screen after logging: 2 items left in the inventory, 1 to use soon and 1 unit wasted.*

### 4.3 Using Food and Sharing Surplus

<img src="./screenshots/04-recipes.png" alt="Recipe ideas" width="360">

*Figure 6: Recipe ideas. Three of the five built-in recipes match the sample inventory: banana milk smoothie, warm banana toast and apple milk oats. The note at the bottom says a connected language model could personalise them later.*

<img src="./screenshots/05-marketplace.png" alt="Surplus marketplace" width="360">

*Figure 7: The surplus marketplace, with two sample community listings (3 apples for Rs. 200 at the student centre, and a free loaf at the library entrance) and an empty "My listings" section. Requests are saved locally and contact no one.*

### 4.4 Insights and Purchase Advice

<img src="./screenshots/06-insights.png" alt="Food insights" width="360">

*Figure 8: Insights after logging: 3 units used, 1 wasted and 1 purchase log, followed by the next-shop advice, the CSV export button and the prototype controls. The monthly "Food use and waste" bars are fixed illustrative values, not the user's logs (see Section 6).*

<img src="./screenshots/08-csv-export.png" alt="Next-shop advice and CSV export" width="520">

*Figure 9: Next-shop advice from the sample banana cycle (bought 10, used 6, wasted 4): "Try 6–7 next time". The averaging rule reproduces the worked example from slide 4 without a trained model. Below it is the "Export food log (CSV)" button.*

### 4.5 Prototype Notes

<img src="./screenshots/10-prototype-readme.png" alt="Prototype notes" width="640">

*Figure 10: The prototype's notes ([prototype/README.md](./prototype/README.md)), listing what is included and what is not connected.*

## 5. Observations

- **ChatGPT Covered a Lot of Ground, but the Group Made the Calls:** Across three stages, ChatGPT helped turn one idea into a feature list, an architecture, five data tables, working code and a slide script. The decisions that shaped the product stayed with the group: what to build, what only to propose, and how to tell users the difference.
- **Designed and Built Are Different Things:** The design has four AI components; the prototype has none of them. The app says so on screen (in the Add food dialog, under the recipes, in "A trained ML model is not connected" and in the prototype controls), which keeps the demonstration honest about what works today.
- **A Simple Rule Can Stand In for the Model, up to a Point:** The next-shop rule reproduces the banana example exactly: 10 bought minus 4 wasted gives 6, and adding about 10% rounds up to 7. It is easy to explain, but it cannot allow for seasons, prices or a change in who is eating. A Random Forest would also need many logged cycles per user before it could beat the rule.
- **The Data Model Carries the AI:** Waste prediction only works if users record what they use and waste; that is why `Food_Usage` and `Food_Waste` are separate tables. Logging must take seconds, so each item has one-tap Used and Waste buttons with the amount pre-filled.
- **Generated Code Needs Testing:** Two bugs were found in the ChatGPT-generated prototype and fixed while preparing this portfolio. The Home screen's "See all" and "Open inventory" links did nothing, and adding food with a photo crashed because the form was read after an `await`.
- **The Marketplace Brings New Risks:** Sharing food between students raises expiry, food-safety and trust questions. The prototype only records a best-before date and a condition, and asks users to list only food that is suitable to share.

## 6. Limitations

- **No Prompt Log:** The ChatGPT conversations were not saved, so the prompts cannot be quoted or checked.
- **Front-End Only:** Data stays in one browser on one device. There are no accounts, no backend and no shared marketplace, and the community listings are samples.
- **No Working AI:** Food recognition, the LLM recipe assistant and the Random Forest model are proposed, not built.
- **Illustrative Chart:** The monthly "Food use and waste" chart on the Insights screen draws fixed values, although its subtitle reads "Your use and waste logs on this device".
- **Simple Matching:** Recipes come from a fixed list of five and match ingredients by name, and reminders use a fixed two-day window.
- **Not Tested with Users:** The prototype was not tried with students, so whether it actually reduces waste is untested.

## 7. Learning Outcomes

- Used an LLM (ChatGPT) as a product-development partner across the design, code and presentation stages, and judged which of its ideas to build and which to keep as proposals.
- Turned an everyday student problem into a product concept, name, target users, feature set and interactive prototype.
- Matched AI techniques to jobs: computer vision and OCR for adding items, a regression model for waste prediction, an LLM for recipe ideas, and plain rules where they are enough.
- Kept a clear line between what the prototype does and what the design proposes, both in the app and in the documentation.
- Worked as a group to present the problem, the product and its design in a short pitch.
