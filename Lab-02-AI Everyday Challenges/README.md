# Lab 02: AI in Everyday Challenges – Group 3: Food Waster

## 1. Laboratory Session

- **Laboratory:** Lab 02 – AI in Everyday Challenges
- **Group:** Group 3 – Food Waster
- **Product Name:** FoodLoop
- **Application Area:** Food Management and Waste Reduction

## 2. Challenge

Students may buy more food than they can eat, forget stored food, or discard leftovers because they are unsure what to do with them.

This group activity focuses on designing a product or service that helps reduce unnecessary food waste. The challenge explores how Artificial Intelligence (AI) and Large Language Models (LLMs) could support better food management, encourage responsible consumption and minimise food wastage.

## 3. Team Members

The FoodLoop concept was developed collaboratively by Group 3 as part of the laboratory activity.

Individual member names and student numbers were not available in the project materials provided.

## 4. Product Concept

- **Product name:** FoodLoop
- **Application type:** Personal food management and surplus food marketplace with proposed AI capabilities.
- **Target users:** University students, individuals and households.
- **Problem addressed:** Food waste caused by over-purchasing, forgotten food, poor inventory management and difficulties managing leftover ingredients.

### Product Overview

FoodLoop is a food management application concept designed to help users monitor purchased food, track consumption and waste, receive reminders and make better purchasing decisions.

The application also introduces a surplus food marketplace where users can list suitable excess food for sharing or affordable sale.

The main goal is to encourage responsible food consumption by combining food inventory management, intelligent recommendations and community food sharing.

## 5. Key Features

### 5.1 Food Inventory Management

Users can add grocery items manually or select images from their device. They can manage food quantities and best-before dates.

Automatic food recognition and barcode scanning are proposed features but are not implemented in the current prototype.

### 5.2 Food Consumption and Waste Tracking

Users can record how much food they consume and how much is wasted. This helps them understand their food consumption patterns.

### 5.3 Expiry Reminders

The application provides in-app reminders for food approaching its best-before date, helping users avoid forgetting stored food.

### 5.4 Recipe Suggestions

Users can explore built-in recipe suggestions based on ingredients available in their food inventory.

A connected LLM-based recipe assistant is proposed as a future enhancement.

### 5.5 Purchase Recommendations

The prototype provides rule-based shopping recommendations using food usage and waste information.

A trained machine learning model for predicting food-waste patterns and recommending future purchasing quantities is proposed as a future enhancement.

### 5.6 Surplus Food Marketplace

Users can create sample listings for suitable surplus food so that other people can purchase or share it.

The current marketplace is a prototype demonstration and does not include a connected backend or real buyer-seller messaging.

### 5.7 Food Log Export

Users can export their food records in CSV format for further analysis.

## 6. LLM-Supported Development Process

The FoodLoop concept explores how generative AI and machine learning can help address everyday food-waste challenges.

The proposed application includes an LLM-based recipe assistant that could suggest recipes using ingredients available in the user's inventory.

The concept also introduces additional AI and machine-learning components:

- Food recognition using images, OCR or barcodes.
- Food waste prediction using a Random Forest Regressor.
- A recommendation engine for suggesting suitable future purchasing quantities.
- AI-supported recipe recommendations.

These components demonstrate potential applications of AI in food management. However, they are proposed capabilities and are not fully integrated into the supplied working prototype.

**Note:** The original LLM prompts and interaction records were not included in the supplied project materials. Therefore, the exact prompts and responses are not reproduced in this documentation.

## 7. Tasks and Implementation

The group developed the FoodLoop product concept, an interactive web prototype and a short presentation explaining the proposed solution.

### 7.1 Prototype Development

The supplied prototype includes the following functionality:

- Adding grocery items manually or through image selection.
- Managing food inventory and quantities.
- Recording food as used or wasted.
- Displaying in-app reminders.
- Exploring built-in recipe suggestions.
- Reviewing rule-based shopping recommendations.
- Creating sample surplus food listings.
- Exporting food records as CSV files.

### 7.2 Technologies Used

| Technology | Purpose |
|---|---|
| HTML | Web page structure |
| CSS | User interface styling |
| JavaScript | Application functionality |
| Browser Local Storage | Local data persistence |

### 7.3 Implementation Limitations

The supplied prototype is a front-end demonstration that uses browser Local Storage. It does not include a connected backend or shared user accounts.

The following features are proposed but are not integrated into the supplied working prototype:

- Automatic AI-based food recognition.
- Barcode scanning.
- A connected LLM recipe assistant.
- A trained Random Forest prediction model.
- Cloud synchronisation.
- Real buyer and seller messaging.
- Scheduled push notifications.

This distinction is important when evaluating the actual implementation against the proposed product concept.

## 8. Results and Evidence

The group produced a FoodLoop product concept, an interactive web prototype and a presentation explaining the proposed system.

### 8.1 Project Files

The following files provide supporting evidence:

| File | Description |
|---|---|
| `index.html` | Interactive FoodLoop web prototype |
| `README.md` | Prototype description and technical limitations |
| `FoodLoop_presentation_2-4_min.pptx` | Group presentation |

### 8.2 Repository Evidence Structure

The supporting files are organised as follows:

- `presentation/` – Group presentation explaining the FoodLoop concept.
- `prototype/` – Interactive FoodLoop web prototype and its documentation.
- `screenshots/` – Ten screenshots demonstrating the prototype interface and functionality.

**Presentation:** [View FoodLoop Presentation](./presentation/FoodLoop_presentation_2-4_min.pptx)

**Prototype:** [View FoodLoop Prototype](./prototype/index.html)

**All Screenshots:** [Open Screenshot Folder](./screenshots/)

### 8.3 Screenshot Evidence

The following screenshots demonstrate the main features and functionality of the FoodLoop prototype.

#### 1. Home Page

![FoodLoop Home Page](./screenshots/01-home.png)

#### 2. Food Inventory

![Food Inventory](./screenshots/02-inventory.png)

#### 3. Adding Food Items

![Adding Food Items](./screenshots/03-add-food.png)

#### 4. Recipe Suggestions

![Recipe Suggestions](./screenshots/04-recipes.png)

#### 5. Surplus Food Marketplace

![Food Marketplace](./screenshots/05-marketplace.png)

#### 6. Food Consumption Insights

![Food Consumption Insights](./screenshots/06-insights.png)

#### 7. Food Expiry Reminders

![Food Expiry Reminders](./screenshots/07-reminders.png)

#### 8. CSV Export

![CSV Export](./screenshots/08-csv-export.png)

#### 9. Prototype Overview

![Prototype Overview](./screenshots/09-prototype-overview.png)

#### 10. Prototype Documentation

![Prototype Documentation](./screenshots/10-prototype-readme.png)

## 9. Final Presentation

The group presentation explains FoodLoop as a personal food management application designed to reduce food waste and encourage responsible consumption.

The presentation explains the main application workflow:

1. **Record:** Add groceries manually or select an image from the device.
2. **Track:** Monitor food quantities used and wasted.
3. **Predict:** Explore how machine learning could identify food-waste patterns.
4. **Recommend:** Suggest recipes and better future purchasing quantities.
5. **Share:** List suitable surplus food through a marketplace.

The presentation also introduces the proposed system architecture, including food inventory management, AI/ML components, reminders, recommendations and the surplus food marketplace.

The overall aim is to demonstrate how AI-supported food management and community sharing could help reduce unnecessary food waste.

## 10. Observations

The activity demonstrated how an everyday challenge can be transformed into a practical technology-based solution.

One important observation was that food purchase, consumption and waste records can provide useful information for understanding food-waste patterns.

The proposed recipe assistant also demonstrates how LLMs could help users find ways to use ingredients they already have instead of purchasing additional food.

Another important observation was the difference between a proposed AI feature and an implemented application feature. Although the FoodLoop concept includes several advanced AI components, the supplied prototype demonstrates mainly front-end food management functionality.

This highlighted the importance of considering technical feasibility when designing AI-powered applications.

## 11. Learning Outcomes

Through this practical activity, I gained experience in:

- Identifying real-world problems that could benefit from AI solutions.
- Exploring product ideas for everyday challenges.
- Understanding potential applications of LLMs in recommendation systems.
- Connecting user requirements with application features.
- Understanding how machine learning could support food-waste prediction.
- Recognising the difference between a working prototype and proposed AI integrations.
- Understanding the importance of food tracking and responsible consumption.
- Collaborating on a group-based technology solution.
- Presenting an AI-supported product concept.

## 12. Conclusion

The Lab 02 activity provided an opportunity to explore how AI and LLM-based technologies could help address everyday food-waste challenges.

Our group developed FoodLoop as a personal food management and surplus-sharing concept, supported by an interactive web prototype and a group presentation.

The activity improved my understanding of applying AI concepts to real-world problems and highlighted the importance of distinguishing between proposed AI capabilities and actual implementation.

It also demonstrated how technology can encourage better food management, reduce unnecessary waste and support more responsible consumption.