# Lab 02: AI in Everyday Challenges — FoodLoop

## 1. Laboratory Session

- **Laboratory:** Lab 02 – AI in Everyday Challenges
- **Group:** Group 3 – The Food Waster
- **Product Name:** FoodLoop
- **Application Area:** Personal Food Management & Student Surplus Food Sharing
- **Deliverables:**
  - Interactive Prototype: [prototype/index.html](./prototype/index.html) ([Prototype Notes](./prototype/README.md))
  - Presentation (2–3 min): [FoodLoop_presentation_2-4_min.pptx](./presentation/FoodLoop_presentation_2-4_min.pptx)
  - Visual Evidence: [screenshots/](./screenshots/)

## 2. Objective

Apply Large Language Models (LLMs) as a product-development partner to address an everyday challenge faced by university students. The activity aims to strengthen critical thinking, problem-solving, and creativity while learning how to translate AI and LLM capabilities into a practical, real-world product concept, visual prototype, and group presentation.

## 3. Tasks and Implementation

### 3.1 Challenge & Target Users

- **Everyday Problem (Group 3 – The Food Waster):** Students frequently buy more groceries than they consume, forget stored items until they expire, or discard leftovers because they are unsure how to cook with them. Meanwhile, other students look for affordable meals and ingredients.
- **Target Users:** University students living independently or in shared accommodation, cost-conscious individuals, and campus communities interested in reducing food waste.

### 3.2 LLM as a Product-Development Partner

An LLM was used during ideation and prototyping to:

- Reframe the student food-waste problem into an end-to-end product workflow (**Record → Track → Predict → Recommend → Share**).
- Brainstorm product names and refine the **FoodLoop** concept—combining personal inventory management with a campus surplus marketplace.
- Structure user flows, feature specifications, and UI copy for a mobile-first web prototype.
- Define where AI/ML adds genuine value inside the product (LLM recipe generation from leftover ingredients, waste-pattern prediction, and food recognition).

> **Note:** Individual group member names/student numbers and raw LLM prompt transcripts were not archived in the project materials; therefore, verbatim prompt logs are not reproduced here.

### 3.3 Product Concept & Key Features (`FoodLoop`)

**FoodLoop** is a mobile-first food management and surplus-sharing application concept designed to help students track groceries, reduce spoilage, make smarter purchasing decisions, and share or sell excess food affordably.

| Feature | Prototype Implementation | Proposed AI / Future Capability |
|---|---|---|
| **Food Inventory Management** | Manual grocery entry, device image selection, quantity & best-before date tracking | Automatic food recognition via camera/OCR and barcode scanning |
| **Consumption & Waste Tracking** | Log items as used or wasted to monitor personal patterns | — |
| **Expiry Reminders** | In-app alerts for items approaching their best-before date | Scheduled push notifications |
| **Recipe Suggestions** | Built-in recipe ideas matched to current inventory ingredients | Connected LLM recipe assistant generating custom leftover meals |
| **Purchase Recommendations** | Rule-based next-shop guidance derived from usage and waste logs | Trained Random Forest Regressor predicting household waste & optimal buy quantities |
| **Surplus Food Marketplace** | Local demo listings to share or offer excess food affordably | Live backend, shared student accounts, and buyer–seller messaging |
| **Food Log Export** | Export food inventory and usage records to CSV | Cloud synchronization across devices |

### 3.4 Visual Prototype Implementation

The visual mock-up ([prototype/index.html](./prototype/index.html)) was built as a self-contained front-end web application:

- **Technologies:** HTML, CSS, JavaScript, and Browser `localStorage` for client-side persistence.
- **Prototype Scope:** Runs directly in a modern browser (or via `localhost` for camera/notification APIs) with illustrative sample inventory and community listings, plus a **Reset demo data** option under *Insights*. It intentionally does not include a live backend, external LLM API calls, or a trained Random Forest model.

### 3.5 Final Presentation (2–3 Minutes)

The group prepared [FoodLoop_presentation_2-4_min.pptx](./presentation/FoodLoop_presentation_2-4_min.pptx) to present:

1. **Problem:** Student food waste alongside demand for affordable food.
2. **Product (`FoodLoop`):** Core features across inventory, reminders, recipes, insights, and surplus sharing.
3. **Development Process & LLM Usage:** How an LLM supported product ideation and prototype design, and how AI components fit into the proposed system architecture.

## 4. Results and Evidence

### 4.1 Supporting Artifacts

| Artifact | Path | Description |
|---|---|---|
| Mobile-First Prototype | [index.html](./prototype/index.html) | Interactive HTML/CSS/JS FoodLoop mock-up |
| Prototype Documentation | [prototype/README.md](./prototype/README.md) | Feature scope and technical limitations |
| Group Presentation | [FoodLoop_presentation_2-4_min.pptx](./presentation/FoodLoop_presentation_2-4_min.pptx) | 2–3 minute pitch deck |
| Visual Evidence | [screenshots/](./screenshots/) | Ten interface and documentation screenshots |

### 4.2 Prototype Screenshots

| Screen | Preview | Screen | Preview |
|---|---|---|---|
| **1. Home** | ![FoodLoop Home Page](./screenshots/01-home.png) | **6. Insights** | ![Food Consumption Insights](./screenshots/06-insights.png) |
| **2. Inventory** | ![Food Inventory](./screenshots/02-inventory.png) | **7. Reminders** | ![Food Expiry Reminders](./screenshots/07-reminders.png) |
| **3. Add Food** | ![Adding Food Items](./screenshots/03-add-food.png) | **8. CSV Export** | ![CSV Export](./screenshots/08-csv-export.png) |
| **4. Recipes** | ![Recipe Suggestions](./screenshots/04-recipes.png) | **9. Prototype Overview** | ![Prototype Overview](./screenshots/09-prototype-overview.png) |
| **5. Marketplace** | ![Food Marketplace](./screenshots/05-marketplace.png) | **10. Prototype Docs** | ![Prototype Documentation](./screenshots/10-prototype-readme.png) |

## 5. Observations

- **LLMs Accelerate Product Ideation:** Using an LLM as a product-development partner made it fast to turn a broad student problem into concrete user stories, feature modules, and a testable visual mock-up.
- **Proposed AI vs. Implemented Prototype:** A critical takeaway was distinguishing between *conceptual AI integrations* (connected LLM recipe assistant, vision-based food recognition, Random Forest waste prediction) and *implemented front-end functionality* (browser `localStorage` and rule-based suggestions). Clearly documenting these boundaries prevents overclaiming in technical evaluations.
- **Adoption & Usability Trade-offs:** For a student-focused tool to reduce waste in practice, logging groceries and checking expiring items must take only seconds; visual reminders and leftover-first recipe matching directly lower that friction.

## 6. Learning Outcomes

- Applied LLMs creatively as a product-development and prototyping partner for an everyday student challenge.
- Translated a real-world problem statement into a structured product concept (`FoodLoop`), target audience definition, feature set, and interactive visual mock-up.
- Identified appropriate roles for Generative AI (recipe ideation from available ingredients) versus traditional ML (waste prediction) and rule-based logic within a single system architecture.
- Practiced critically evaluating technical feasibility and clearly separating working prototype scope from proposed future AI features.
- Collaborated as a group to communicate the problem, product, development process, and AI integration in a concise 2–3 minute presentation.
