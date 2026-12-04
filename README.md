# FormuLabAI_Kim_Nguyen_ITAI2372

### Project Title: FormuLab AI – Intelligent Food Formulation Assistant

### Problem statement 

Food product development requires knowledge of ingredient functionality, food chemistry, processing conditions, and formulation principles. Developing or troubleshooting a formulation can involve extensive research and repeated experimentation.

### Proposed solution

FormuLab AI is an AI-powered assistant designed to help food developers understand ingredient functions, explore formulation adjustments, and troubleshoot common food formulation problems.

For example, a user could ask:

- Why is my sauce separating into oil and water?
  
- How can I improve the texture of a starch-based sauce?
  
- What is the function of xanthan gum in a food formulation?
  
- What ingredients might help improve moisture retention in baked products?
  
The application would generate explanations and potential recommendations based on food science principles.

## Features

### 1. AI Formulation Assistant
- Answers food formulation and ingredient-related questions.
- Uses Gemini AI to interpret user questions.
- Connects AI responses with structured food science knowledge.
- Supports formulation calculations and experiment planning through tool integration.

### 2. Formulation Calculator
- Calculates ingredient quantities based on formulation percentages.
- Supports different batch sizes.
- Checks formulation percentages and total composition.
- Displays ingredient quantities in grams.

### 3. Experiment Planner
- Generates low, baseline, and high formulation trials.
- Adjusts a balancing ingredient to maintain 100% total composition.
- Calculates ingredient quantities for each trial.
- Supports preliminary formulation screening.

### 4. Food Troubleshooting
- Identifies potential formulation problems.
- Provides possible causes and suggested investigations.
- Covers issues such as:
  - Oil-water separation
  - Excessive thickness
  - Syneresis
  - Weak gel structure
  - Poor moisture retention

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Google Colab | Development and testing environment |
| Gradio | Interactive user interface |
| Google Gemini API | Generative AI and tool integration |
| Pandas | Ingredient database and formulation tables |
| NumPy | Numerical operations |
| Google GenAI SDK | Gemini API integration |

## Project Structure

```text
FormuLab-AI/
│
├── requirements.txt
├── README.md
│
└── data/
    └── ingredients.csv
    └── starch_experiment_plan.csv
└── results/
    └── AI Assistant.png
    └── Experiment Planner.png
    └── Formulation Calculator.png
    └── Troubleshooting.png
└── FormuLab AI.pptx
```
