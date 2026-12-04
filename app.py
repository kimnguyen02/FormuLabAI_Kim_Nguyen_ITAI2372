"""
FormuLab AI
AI-powered educational food formulation and product development assistant.

Run locally:
    pip install -r requirements.txt
    # Set GEMINI_API_KEY in your environment
    python app.py
"""

import os
import re
from typing import Dict, Any

import pandas as pd
import gradio as gr
from google import genai
from google.genai import types
from dotenv import load_dotenv

load_dotenv()  # Loads a local .env file when present; .env is git-ignored.


# ---------------------------------------------------------------------
# 1. CONFIGURATION
# ---------------------------------------------------------------------

MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
_client = None

def get_gemini_client():
    """Create the Gemini client lazily using an environment variable."""
    global _client

    if _client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add your Gemini API key "
                "as an environment variable before using the AI Assistant."
            )
        _client = genai.Client(api_key=api_key)

    return _client


# ---------------------------------------------------------------------
# 2. INGREDIENT KNOWLEDGE DATABASE (Module 1)
# ---------------------------------------------------------------------

ingredients = [
    {
        "ingredient_id": "ING001",
        "ingredient": "Native starch",
        "functional_group": "Starch",
        "primary_function": "Thickening and texture development",
        "applications": "Sauces, soups, bakery, desserts",
        "considerations": "Thickening depends on starch type, concentration, heating, and available water."
    },
    {
        "ingredient_id": "ING002",
        "ingredient": "Modified starch",
        "functional_group": "Starch",
        "primary_function": "Thickening and stability",
        "applications": "Sauces, frozen foods, dressings",
        "considerations": "Different modifications provide different resistance to heat, acid, shear, or freezing."
    },
    {
        "ingredient_id": "ING003",
        "ingredient": "Xanthan gum",
        "functional_group": "Hydrocolloid",
        "primary_function": "Thickening and suspension stabilization",
        "applications": "Sauces, dressings, beverages",
        "considerations": "Can increase viscosity at relatively low concentrations; dispersion and hydration matter."
    },
    {
        "ingredient_id": "ING004",
        "ingredient": "Guar gum",
        "functional_group": "Hydrocolloid",
        "primary_function": "Thickening and water binding",
        "applications": "Dairy, sauces, bakery",
        "considerations": "Hydration conditions and interactions with other hydrocolloids affect performance."
    },
    {
        "ingredient_id": "ING005",
        "ingredient": "Lecithin",
        "functional_group": "Emulsifier",
        "primary_function": "Emulsion formation and stabilization",
        "applications": "Chocolate, bakery, dressings",
        "considerations": "Performance depends on oil type, water phase, processing, and emulsifier concentration."
    },
    {
        "ingredient_id": "ING006",
        "ingredient": "Mono- and diglycerides",
        "functional_group": "Emulsifier",
        "primary_function": "Emulsification and texture modification",
        "applications": "Bakery, dairy, frozen desserts",
        "considerations": "Function depends on the specific product grade and formulation."
    },
    {
        "ingredient_id": "ING007",
        "ingredient": "Glycerol",
        "functional_group": "Humectant and plasticizer",
        "primary_function": "Moisture retention and flexibility",
        "applications": "Bakery, confectionery, edible films",
        "considerations": "Can affect water activity, texture, flexibility, and sweetness."
    },
    {
        "ingredient_id": "ING008",
        "ingredient": "Pectin",
        "functional_group": "Hydrocolloid",
        "primary_function": "Gelling and stabilization",
        "applications": "Jams, fruit preparations, dairy",
        "considerations": "Gel formation depends on pectin type, pH, soluble solids, and calcium where applicable."
    },
    {
        "ingredient_id": "ING009",
        "ingredient": "Citric acid",
        "functional_group": "Acidulant",
        "primary_function": "Acidity and pH adjustment",
        "applications": "Beverages, sauces, confectionery",
        "considerations": "The required amount depends on buffering capacity and target pH."
    },
    {
        "ingredient_id": "ING010",
        "ingredient": "Sucrose",
        "functional_group": "Sweetener",
        "primary_function": "Sweetness and bulk",
        "applications": "Bakery, beverages, confectionery",
        "considerations": "Also affects browning, water activity, texture, and crystallization."
    },
    {
        "ingredient_id": "ING011",
        "ingredient": "Vegetable oil",
        "functional_group": "Lipid",
        "primary_function": "Fat source and mouthfeel",
        "applications": "Dressings, sauces, bakery, snacks",
        "considerations": "Oil type affects flavor, oxidation stability, melting behavior, and emulsion properties."
    },
    {
        "ingredient_id": "ING012",
        "ingredient": "Whey protein concentrate",
        "functional_group": "Protein",
        "primary_function": "Protein enrichment and functional structure",
        "applications": "Dairy, beverages, bakery",
        "considerations": "Solubility and heat-related behavior depend on protein composition and processing conditions."
    },
    {
        "ingredient_id": "ING013",
        "ingredient": "Sodium chloride",
        "functional_group": "Salt",
        "primary_function": "Flavor enhancement and functional modification",
        "applications": "Sauces, snacks, bakery",
        "considerations": "Can influence flavor, protein interactions, and water activity."
    },
    {
        "ingredient_id": "ING014",
        "ingredient": "Baking powder",
        "functional_group": "Leavening agent",
        "primary_function": "Gas production and volume development",
        "applications": "Cakes, muffins, biscuits",
        "considerations": "Leavening behavior depends on acid-base composition, moisture, and heating."
    },
    {
        "ingredient_id": "ING015",
        "ingredient": "Skim milk powder",
        "functional_group": "Dairy ingredient",
        "primary_function": "Milk solids and protein contribution",
        "applications": "Dairy, bakery, beverages",
        "considerations": "Can affect flavor, solids content, browning, and water absorption."
    }
]

ingredient_df = pd.DataFrame(ingredients)


# ---------------------------------------------------------------------
# 3. INGREDIENT SEARCH AND RECOMMENDATION (Module 2)
# ---------------------------------------------------------------------

def find_ingredients(functional_group: str) -> pd.DataFrame:
    results = ingredient_df[
        ingredient_df["functional_group"].str.contains(
            functional_group, case=False, na=False
        )
    ]
    return results[["ingredient", "primary_function", "applications"]].reset_index(drop=True)


def search_ingredients(keyword: str) -> pd.DataFrame:
    searchable_columns = [
        "ingredient",
        "functional_group",
        "primary_function",
        "applications",
        "considerations"
    ]
    mask = ingredient_df[searchable_columns].apply(
        lambda column: column.str.contains(
            keyword, case=False, na=False, regex=False
        )
    ).any(axis=1)
    return ingredient_df[mask].reset_index(drop=True)


def recommend_ingredients(food_application: str, desired_function: str) -> pd.DataFrame:
    application_match = ingredient_df["applications"].str.contains(
        food_application, case=False, na=False, regex=False
    )
    function_match = ingredient_df["primary_function"].str.contains(
        desired_function, case=False, na=False, regex=False
    )
    return ingredient_df[
        application_match & function_match
    ].reset_index(drop=True)


# ---------------------------------------------------------------------
# 4. FORMULATION CALCULATOR (Module 3)
# ---------------------------------------------------------------------

def calculate_formulation(formulation: Dict[str, float], batch_size: float) -> pd.DataFrame:
    if not formulation:
        raise ValueError("Please enter at least one ingredient.")

    if batch_size is None or float(batch_size) <= 0:
        raise ValueError("Batch size must be greater than zero.")

    df = pd.DataFrame(
        list(formulation.items()),
        columns=["Ingredient", "Percentage"]
    )
    df["Percentage"] = pd.to_numeric(df["Percentage"], errors="raise")

    if (df["Percentage"] < 0).any():
        raise ValueError("Ingredient percentages cannot be negative.")
    if (df["Percentage"] > 100).any():
        raise ValueError("An individual ingredient cannot exceed 100%.")

    df["Quantity (g)"] = (df["Percentage"] / 100) * float(batch_size)
    return df


# ---------------------------------------------------------------------
# 5. TROUBLESHOOTING KNOWLEDGE BASE (Module 4)
# ---------------------------------------------------------------------

troubleshooting_rules = [
    {
        "problem": "oil_water_separation",
        "display_name": "Oil-water separation",
        "possible_causes": [
            "Insufficient emulsifier concentration",
            "Inappropriate emulsifier type",
            "Large oil droplet size",
            "Inadequate mixing or homogenization",
            "Unsuitable processing or storage temperature"
        ],
        "investigations": [
            "Review emulsifier type and concentration",
            "Examine droplet size and distribution",
            "Review mixing speed and homogenization conditions",
            "Check processing and storage temperature"
        ]
    },
    {
        "problem": "excessive_thickness",
        "display_name": "Excessive thickness",
        "possible_causes": [
            "Excessive starch or hydrocolloid concentration",
            "Low water content",
            "Excessive water loss during processing",
            "Changes in processing temperature"
        ],
        "investigations": [
            "Review starch and hydrocolloid concentrations",
            "Check ingredient weighing records",
            "Measure moisture content",
            "Review heating time and temperature"
        ]
    },
    {
        "problem": "syneresis",
        "display_name": "Syneresis (water separation)",
        "possible_causes": [
            "Weak water-holding capacity",
            "Starch retrogradation",
            "Inappropriate hydrocolloid concentration",
            "Freeze-thaw instability",
            "Unsuitable storage conditions"
        ],
        "investigations": [
            "Review starch and hydrocolloid types and concentrations",
            "Measure separated liquid",
            "Evaluate storage temperature and duration",
            "Compare fresh and stored samples"
        ]
    },
    {
        "problem": "weak_gel_structure",
        "display_name": "Weak gel structure",
        "possible_causes": [
            "Insufficient gelling agent",
            "Unsuitable pH",
            "Inadequate calcium availability for calcium-dependent gels",
            "Insufficient heating or cooling conditions",
            "Excessive water content"
        ],
        "investigations": [
            "Review gelling agent concentration",
            "Measure product pH",
            "Check calcium availability where relevant",
            "Review heating and cooling conditions",
            "Compare gel strength across trial formulations"
        ]
    },
    {
        "problem": "poor_moisture_retention",
        "display_name": "Poor moisture retention",
        "possible_causes": [
            "Insufficient humectant",
            "Low water-binding capacity",
            "Excessive moisture loss during processing",
            "Inappropriate packaging",
            "Unsuitable storage conditions"
        ],
        "investigations": [
            "Review humectant and water-binding ingredient levels",
            "Measure moisture content and water activity",
            "Review processing conditions",
            "Evaluate packaging and storage conditions"
        ]
    }
]


# ---------------------------------------------------------------------
# 6. EXPERIMENT PLANNER (Module 5)
# ---------------------------------------------------------------------

def create_balanced_experiment(
    formulation: Dict[str, float],
    ingredient_name: str,
    low_percentage: float,
    high_percentage: float,
    balancing_ingredient: str = "Water",
    batch_size: float = 1000
) -> pd.DataFrame:
    if ingredient_name not in formulation:
        raise ValueError("Selected ingredient not found.")
    if balancing_ingredient not in formulation:
        raise ValueError("Balancing ingredient not found.")
    if ingredient_name == balancing_ingredient:
        raise ValueError("The two ingredients must be different.")
    if any(float(value) < 0 for value in formulation.values()):
        raise ValueError("Percentages cannot be negative.")
    if not abs(sum(float(value) for value in formulation.values()) - 100) < 0.01:
        raise ValueError("Starting formulation must total 100%.")
    if batch_size is None or float(batch_size) <= 0:
        raise ValueError("Batch size must be greater than zero.")

    baseline = float(formulation[ingredient_name])
    low_percentage = float(low_percentage)
    high_percentage = float(high_percentage)

    if low_percentage < 0 or high_percentage < 0:
        raise ValueError("Percentages cannot be negative.")
    if low_percentage >= high_percentage:
        raise ValueError("Low must be less than high.")

    trials = {
        "Low": low_percentage,
        "Baseline": baseline,
        "High": high_percentage
    }

    results = []
    for trial_name, new_percentage in trials.items():
        trial = {key: float(value) for key, value in formulation.items()}
        difference = new_percentage - baseline
        trial[ingredient_name] = new_percentage
        trial[balancing_ingredient] -= difference

        if trial[balancing_ingredient] < 0:
            raise ValueError("Balancing ingredient becomes negative.")

        row = {
            "Trial": trial_name,
            "Total (%)": sum(trial.values())
        }
        for ingredient, percentage in trial.items():
            row[ingredient + " (%)"] = percentage
            row[ingredient + " (g)"] = (percentage / 100) * float(batch_size)

        results.append(row)

    return pd.DataFrame(results)


# ---------------------------------------------------------------------
# 7. KNOWLEDGE RETRIEVAL (Module 6)
# ---------------------------------------------------------------------

def retrieve_formulation_knowledge(question: str) -> Dict[str, Any]:
    q = question.lower()

    problem_keywords = {
        "oil_water_separation": [
            "oil-water separation", "oil and water", "oil separates",
            "oil separation", "emulsion instability", "emulsion separates",
            "emulsion breaking"
        ],
        "syneresis": [
            "syneresis", "gel releases water", "gel releasing water",
            "water released from gel", "water leaking from gel",
            "starch gel releases water"
        ],
        "excessive_thickness": [
            "too thick", "excessive thickness", "too viscous",
            "excessive viscosity"
        ],
        "weak_gel_structure": [
            "weak gel", "weak gel structure", "gel is too weak"
        ],
        "poor_moisture_retention": [
            "poor moisture retention", "losing moisture",
            "product drying out", "too dry"
        ]
    }

    troubleshooting_matches = []
    for rule in troubleshooting_rules:
        keywords = problem_keywords.get(rule["problem"], [])
        if any(keyword in q for keyword in keywords):
            troubleshooting_matches.append(rule)

    related_ingredient_ids = {
        "oil_water_separation": ["ING005", "ING003", "ING004", "ING011"],
        "syneresis": ["ING001", "ING002", "ING003", "ING004", "ING008"],
        "excessive_thickness": ["ING001", "ING002", "ING003", "ING004"],
        "weak_gel_structure": ["ING008", "ING003", "ING004"],
        "poor_moisture_retention": ["ING007", "ING001", "ING002", "ING004"]
    }

    selected_ids = []
    for rule in troubleshooting_matches:
        selected_ids.extend(
            related_ingredient_ids.get(rule["problem"], [])
        )

    if not troubleshooting_matches:
        stop_words = {
            "the", "a", "an", "is", "are", "my", "how", "what",
            "can", "i", "to", "for", "of", "in", "with", "and",
            "it", "why", "do", "does", "be", "could", "should",
            "help", "improve", "during", "storage", "product", "food"
        }
        keywords = [
            word.strip(".,?!")
            for word in q.split()
            if word.strip(".,?!") not in stop_words
        ]
        search_columns = [
            "ingredient", "functional_group", "primary_function",
            "applications", "considerations"
        ]
        scores = {}
        for _, row in ingredient_df.iterrows():
            score = sum(
                1 for keyword in keywords
                if any(
                    keyword in str(row[column]).lower()
                    for column in search_columns
                )
            )
            if score > 0:
                scores[row["ingredient_id"]] = score
        selected_ids.extend(
            sorted(scores, key=scores.get, reverse=True)[:5]
        )

    ingredient_matches = ingredient_df[
        ingredient_df["ingredient_id"].isin(set(selected_ids))
    ].copy()

    return {
        "ingredients": ingredient_matches,
        "troubleshooting": troubleshooting_matches
    }


def formulab_assistant(question: str) -> str:
    if not question or not question.strip():
        return "Please enter a formulation question."

    knowledge = retrieve_formulation_knowledge(question)
    output = [
        "# FORMULAB AI — FOOD FORMULATION ASSISTANT",
        f"### Your Question\n{question}"
    ]

    if knowledge["troubleshooting"]:
        output.append("## Potential Formulation Issues")
        for rule in knowledge["troubleshooting"]:
            output.append(f"### Problem: {rule['display_name']}")
            output.append("**Possible causes:**")
            output.extend(f"- {cause}" for cause in rule["possible_causes"])
            output.append("\n**Suggested investigations:**")
            output.extend(f"- {item}" for item in rule["investigations"])

    if not knowledge["ingredients"].empty:
        output.append("## Relevant Ingredient Knowledge")
        table = knowledge["ingredients"][
            ["ingredient", "functional_group", "primary_function", "considerations"]
        ].reset_index(drop=True)
        output.append(table.to_markdown(index=False))

    if not knowledge["troubleshooting"] and knowledge["ingredients"].empty:
        output.append(
            "No direct match was found in the current knowledge base. "
            "Please provide more details."
        )

    output.append("## Food Science Reminder")
    output.append(
        "These are preliminary suggestions. Investigate the product and "
        "validate potential causes through appropriate laboratory testing."
    )
    return "\n\n".join(output)


# ---------------------------------------------------------------------
# 8. GEMINI FUNCTION-CALLING INTEGRATION (Module 7)
# ---------------------------------------------------------------------

def formulation_tool(formulation, batch_size):
    return calculate_formulation(formulation=formulation, batch_size=batch_size)


def experiment_tool(
    formulation,
    ingredient_name,
    low_percentage,
    high_percentage,
    balancing_ingredient="Water",
    batch_size=1000
):
    return create_balanced_experiment(
        formulation=formulation,
        ingredient_name=ingredient_name,
        low_percentage=low_percentage,
        high_percentage=high_percentage,
        balancing_ingredient=balancing_ingredient,
        batch_size=batch_size
    )


def format_tool_result(tool_name: str, result: pd.DataFrame) -> str:
    """Convert Python tool results into concise Markdown for Gemini."""
    df = pd.DataFrame(result)

    if tool_name == "formulation_tool":
        display_df = df[["Ingredient", "Percentage", "Quantity (g)"]].copy()
        display_df["Quantity (g)"] = display_df["Quantity (g)"].round(2)
        return display_df.to_markdown(index=False)

    if tool_name == "experiment_tool":
        ingredient_columns = [col for col in df.columns if col.endswith("(g)")]
        output = []
        for col in ingredient_columns:
            ingredient = col.replace(" (g)", "")
            row = {"Ingredient": ingredient}
            for _, trial in df.iterrows():
                row[trial["Trial"]] = round(float(trial[col]), 2)
            output.append(row)
        return pd.DataFrame(output).to_markdown(index=False)

    return df.to_markdown(index=False)


formulation_function = types.FunctionDeclaration(
    name="formulation_tool",
    description="Calculate ingredient quantities in grams for a specified batch size.",
    parameters={
        "type": "OBJECT",
        "properties": {
            "formulation": {
                "type": "OBJECT",
                "description": "Dictionary of ingredient names and percentages."
            },
            "batch_size": {
                "type": "NUMBER",
                "description": "Total batch size in grams."
            }
        },
        "required": ["formulation", "batch_size"]
    }
)

experiment_function = types.FunctionDeclaration(
    name="experiment_tool",
    description=(
        "Create low, baseline, and high formulation trials by varying one "
        "ingredient and adjusting a balancing ingredient."
    ),
    parameters={
        "type": "OBJECT",
        "properties": {
            "formulation": {"type": "OBJECT"},
            "ingredient_name": {"type": "STRING"},
            "low_percentage": {"type": "NUMBER"},
            "high_percentage": {"type": "NUMBER"},
            "balancing_ingredient": {"type": "STRING"},
            "batch_size": {"type": "NUMBER"}
        },
        "required": [
            "formulation", "ingredient_name",
            "low_percentage", "high_percentage"
        ]
    }
)

formulab_tools = types.Tool(
    function_declarations=[formulation_function, experiment_function]
)


def execute_formulab_tool(function_call):
    tool_name = function_call.name
    args = dict(function_call.args)

    if tool_name == "formulation_tool":
        result = formulation_tool(
            formulation=args["formulation"],
            batch_size=args["batch_size"]
        )
    elif tool_name == "experiment_tool":
        result = experiment_tool(
            formulation=args["formulation"],
            ingredient_name=args["ingredient_name"],
            low_percentage=args["low_percentage"],
            high_percentage=args["high_percentage"],
            balancing_ingredient=args.get("balancing_ingredient", "Water"),
            batch_size=args.get("batch_size", 1000)
        )
    else:
        raise ValueError(f"Unknown tool: {tool_name}")

    return format_tool_result(tool_name, result)


def clean_formulab_output(text: str) -> str:
    text = text.replace("\\n", "\n")
    text = text.replace("\\t", "\t")
    text = text.replace("\\*", "*")
    text = text.replace("\\#", "#")
    text = text.replace("\\|", "|")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def formulab_tool_assistant(question: str) -> str:
    if not question or not question.strip():
        return "Please enter a question."

    client = get_gemini_client()

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=question,
        config=types.GenerateContentConfig(
            tools=[formulab_tools],
            system_instruction="""
You are FormuLab AI, an educational food formulation assistant.

Available tools:
- formulation_tool: Calculate ingredient quantities.
- experiment_tool: Create experimental formulations.

Instructions:
- Use tools for calculations and experiment planning.
- Never invent calculated quantities.
- Explain results clearly.
- Distinguish scientific facts from hypotheses.
- Do not claim formulations are validated or safe.
- If no tool is needed, answer using food science knowledge.
"""
        )
    )

    function_calls = response.function_calls

    if function_calls:
        tool_responses = []
        for function_call in function_calls:
            result = execute_formulab_tool(function_call)
            tool_responses.append(
                types.Part.from_function_response(
                    name=function_call.name,
                    response={"result": result}
                )
            )

        if not response.candidates:
            raise RuntimeError("Gemini did not return a candidate for the tool call.")

        final_response = client.models.generate_content(
            model=MODEL_NAME,
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=question)]
                ),
                response.candidates[0].content,
                types.Content(role="user", parts=tool_responses)
            ],
            config=types.GenerateContentConfig(
                system_instruction="""
You are FormuLab AI.
Explain the actual results returned by Python.
Preserve all calculated values accurately.
Do not invent experimental findings.
Format results using readable Markdown tables.
"""
            )
        )
        return clean_formulab_output(final_response.text or "")

    return clean_formulab_output(response.text or "")


# ---------------------------------------------------------------------
# 9. GRADIO INTERFACE (Module 8)
# ---------------------------------------------------------------------

DEFAULT_FORMULATION = """Water: 60
Vegetable oil: 20
Sugar: 8
Vinegar: 7
Modified starch: 3
Salt: 1
Xanthan gum: 0.5
Other ingredients: 0.5"""


def parse_formulation_text(formulation_text: str) -> Dict[str, float]:
    formulation = {}
    if not formulation_text or not formulation_text.strip():
        raise ValueError("Please enter a formulation.")

    for line_number, line in enumerate(formulation_text.strip().splitlines(), start=1):
        if not line.strip():
            continue
        if ":" not in line:
            raise ValueError(
                f"Line {line_number} must use the format Ingredient: percentage."
            )
        ingredient, percentage = line.split(":", 1)
        ingredient = ingredient.strip()
        if not ingredient:
            raise ValueError(f"Ingredient name is missing on line {line_number}.")
        try:
            formulation[ingredient] = float(
                percentage.strip().replace("%", "")
            )
        except ValueError:
            raise ValueError(
                f"Invalid percentage for {ingredient!r} on line {line_number}."
            )

    if not formulation:
        raise ValueError("Please enter at least one ingredient.")
    return formulation


def ai_assistant_interface(question):
    try:
        return formulab_tool_assistant(question)
    except Exception as exc:
        return f"**FormuLab AI error:** {exc}"


def formulation_calculator_interface(formulation_text, batch_size):
    try:
        formulation = parse_formulation_text(formulation_text)
        results = calculate_formulation(formulation, float(batch_size))
        total = results["Percentage"].sum()
        status = (
            f"**Total formulation:** {total:.2f}%  \n"
            f"**Target batch size:** {float(batch_size):,.2f} g  \n"
            f"**Status:** "
            + (
                "Formulation totals approximately 100%."
                if abs(total - 100) < 0.01
                else f"Formulation is {'short by' if total < 100 else 'over by'} "
                     f"{abs(100-total):.2f}%."
            )
        )
        return results.round(4), status
    except Exception as exc:
        return pd.DataFrame(columns=["Ingredient", "Percentage", "Quantity (g)"]), f"**Error:** {exc}"


def experiment_planner_interface(
    formulation_text,
    ingredient_name,
    low_percentage,
    high_percentage,
    balancing_ingredient,
    batch_size
):
    try:
        formulation = parse_formulation_text(formulation_text)
        results = create_balanced_experiment(
            formulation=formulation,
            ingredient_name=ingredient_name,
            low_percentage=float(low_percentage),
            high_percentage=float(high_percentage),
            balancing_ingredient=balancing_ingredient,
            batch_size=float(batch_size)
        )
        status = (
            "Each trial is balanced to 100%. Changing the selected ingredient "
            "also changes the balancing ingredient by the opposite amount. "
            "This is a screening comparison, not a full statistical DOE."
        )
        return results.round(4), status
    except Exception as exc:
        return pd.DataFrame(), f"**Error:** {exc}"


def troubleshooting_interface(problem):
    if not problem or not problem.strip():
        return "Please describe your food formulation problem."
    return formulab_assistant(problem)


with gr.Blocks(title="FormuLab AI") as demo:

    gr.Markdown("""
    # 🧪 FormuLab AI
    ### AI-Powered Food Formulation Assistant

    Explore food ingredients, calculate formulations, plan experiments,
    and troubleshoot product development challenges.
    """)

    with gr.Tabs():

        with gr.Tab("AI Assistant"):
            gr.Markdown("### Ask FormuLab AI")
            question_input = gr.Textbox(
                label="Your food science question",
                placeholder="Example: How can I prevent oil-water separation in sauce?",
                lines=4
            )
            assistant_button = gr.Button("Ask FormuLab AI", variant="primary")
            assistant_output = gr.Markdown()
            assistant_button.click(
                fn=ai_assistant_interface,
                inputs=question_input,
                outputs=assistant_output
            )

        with gr.Tab("Formulation Calculator"):
            gr.Markdown("### Calculate ingredient quantities")
            formulation_input = gr.Textbox(
                label="Enter formulation (one ingredient per line)",
                value=DEFAULT_FORMULATION,
                lines=9
            )
            batch_input = gr.Number(label="Batch size (grams)", value=1000, minimum=0)
            calculate_button = gr.Button("Calculate Formulation", variant="primary")
            calculator_output = gr.Dataframe(
                label="Calculated Formulation",
                interactive=False
            )
            calculator_status = gr.Markdown()
            calculate_button.click(
                fn=formulation_calculator_interface,
                inputs=[formulation_input, batch_input],
                outputs=[calculator_output, calculator_status]
            )

        with gr.Tab("Experiment Planner"):
            gr.Markdown("### Plan formulation experiments")
            experiment_formulation = gr.Textbox(
                label="Baseline formulation",
                value=DEFAULT_FORMULATION,
                lines=9
            )
            ingredient_choice = gr.Dropdown(
                choices=list(parse_formulation_text(DEFAULT_FORMULATION).keys()),
                value="Modified starch",
                label="Ingredient to investigate"
            )
            low_value = gr.Number(label="Low percentage", value=2.5, minimum=0)
            high_value = gr.Number(label="High percentage", value=3.5, minimum=0)
            balancing_choice = gr.Textbox(label="Balancing ingredient", value="Water")
            experiment_batch = gr.Number(label="Batch size (grams)", value=1000, minimum=0)
            experiment_button = gr.Button("Generate Experiment", variant="primary")
            experiment_output = gr.Dataframe(
                label="Experimental Formulations",
                interactive=False
            )
            experiment_status = gr.Markdown()
            experiment_button.click(
                fn=experiment_planner_interface,
                inputs=[
                    experiment_formulation,
                    ingredient_choice,
                    low_value,
                    high_value,
                    balancing_choice,
                    experiment_batch
                ],
                outputs=[experiment_output, experiment_status]
            )

        with gr.Tab("Troubleshooting"):
            gr.Markdown("### Food Formulation Troubleshooting")
            problem_input = gr.Textbox(
                label="Describe your product problem",
                placeholder="Example: My sauce separates into oil and water during storage.",
                lines=4
            )
            troubleshooting_button = gr.Button("Analyze Problem", variant="primary")
            troubleshooting_output = gr.Markdown()
            troubleshooting_button.click(
                fn=troubleshooting_interface,
                inputs=problem_input,
                outputs=troubleshooting_output
            )

    gr.Markdown("""
    ---
    *FormuLab AI is an educational and experimental support tool.
    Formulations require laboratory validation before practical use.*
    """)


if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft())
