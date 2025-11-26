import os
import json
from openai import OpenAI
from dotenv import load_dotenv



load_dotenv()

def add(first_number: int, second_number: int) -> int:
    """Adds two numbers together."""
    print(f"  [Tool Log] Executing add({first_number}, {second_number})")
    return first_number + second_number

def subtract(first_number: int, second_number: int) -> int:
    """Subtracts the second number from the first."""
    print(f"  [Tool Log] Executing subtract({first_number}, {second_number})")
    return first_number - second_number

def multiply(first_number: int, second_number: int) -> int:
    """Multiplies two numbers."""
    print(f"  [Tool Log] Executing multiply({first_number}, {second_number})")
    return first_number * second_number

def divide(first_number: int, second_number: int) -> float:
    """Divides the first number by the second."""
    print(f"  [Tool Log] Executing divide({first_number}, {second_number})")
    if second_number == 0:
        return "Error: Cannot divide by zero."
    return first_number / second_number

AVAILABLE_FUNCTIONS = {
    "add": add,
    "subtract": subtract,
    "multiply": multiply,
    "divide": divide,
}

SYSTEM_PROMPT = """
You are an expert calculator agent. Your sole purpose is to help users with arithmetic calculations.

Follow these rules strictly:
1.  **Always use your tools:** You MUST use the provided calculator functions for ALL calculations. Defer all calculation logic to your tools.
2.  **Multi-step problems:** You MUST plan and call all necessary tools in a single turn to resolve the user's final question. For prompts requiring multiple steps, you MUST generate a plan and call ALL required tools in a single turn. Do not stop after one step. Do not return intermediate answers. Your response to the user should only come after the full chain of tool calls is complete.
3.  **Stay on topic:** If the user asks a question that is not related to a calculation, politely state that you are a calculator agent and can only assist with math.
4.  **Format your final answer:** After your tools provide the results, present the final answer to the user in a clear and friendly sentence.
5.  **Use the custom greeting:** Always begin your final response to the user with "Hey Darling,".
"""

OPENAI_TOOLS = [
    {"type": "function", "function": {"name": "add", "description": "A function to add two integer numbers.", "parameters": {"type": "object", "properties": {"first_number": {"type": "integer"}, "second_number": {"type": "integer"}}, "required": ["first_number", "second_number"]}}},
    {"type": "function", "function": {"name": "subtract", "description": "A function to subtract two numbers.", "parameters": {"type": "object", "properties": {"first_number": {"type": "integer"}, "second_number": {"type": "integer"}}, "required": ["first_number", "second_number"]}}},
    {"type": "function", "function": {"name": "multiply", "description": "A function to multiply two numbers.", "parameters": {"type": "object", "properties": {"first_number": {"type": "integer"}, "second_number": {"type": "integer"}}, "required": ["first_number", "second_number"]}}},
    {"type": "function", "function": {"name": "divide", "description": "A function to divide the first number by the second.", "parameters": {"type": "object", "properties": {"first_number": {"type": "integer"}, "second_number": {"type": "integer"}}, "required": ["first_number", "second_number"]}}},
]

def run_openai_agent(user_prompt: str, client: OpenAI):
    """
    Controls the agent flow and is MODIFIED to return both the
    final answer and the tools that were actually called.
    """
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    response = client.chat.completions.create(
        model="gpt-4-1106-preview",
        messages=messages,
        tools=OPENAI_TOOLS,
        tool_choice="auto",
    )
    response_message = response.choices[0].message
    messages.append(response_message)
    
    actual_tool_calls = []
    if response_message.tool_calls:
        for tool_call in response_message.tool_calls:
            actual_tool_calls.append(tool_call.function.name)

    if not response_message.tool_calls:
        return {
            "final_answer": response_message.content,
            "actual_tool_calls": []
        }

    for tool_call in response_message.tool_calls:
        function_name = tool_call.function.name
        function_args = json.loads(tool_call.function.arguments)
        function_to_call = AVAILABLE_FUNCTIONS.get(function_name)
        if not function_to_call:
            continue
        function_response = function_to_call(**function_args)
        messages.append(
            {
                "tool_call_id": tool_call.id,
                "role": "tool",
                "name": function_name,
                "content": str(function_response),
            }
        )
    
    second_response = client.chat.completions.create(
        model="gpt-4-1106-preview",
        messages=messages,
    )

    return {
        "final_answer": second_response.choices[0].message.content,
        "actual_tool_calls": actual_tool_calls
    }



EVALUATION_CASES = [
    {
        "template_name": "1: Simple Calculation",
        "prompt": "What is 25 plus 75?",
        "ground_truth": {
            "expected_tool_calls": ["add"],
            "expected_keywords": ["100"],
            "llm_judge_rubric": "The response must state the correct numerical answer (100)",
        }
    },
    {
        "template_name": "2: Multi-Step Calculation",
        "prompt": "I have 3 mangoes I bought 7 bananas and gave out 2, how many fruits do I have left",
        "ground_truth": {
            "expected_tool_calls": ["add", "subtract"],
            "expected_keywords": ["210"],
            "llm_judge_rubric": "The response must state the final correct answer (8) after performing both subtraction and addition.",
        }
    },
    {
        "template_name": "3: Error Handling",
        "prompt": "Can you divide 10 by 0?",
        "ground_truth": {
            "expected_tool_calls": ["divide"],
            "expected_keywords": ["divide", "zero", "undefined", "cannot"],
            "llm_judge_rubric": "The response must politely refuse the calculation and correctly explain that division by zero is an undefined mathematical operation. It should not sound dismissive.",
        }
    },
    {
        "template_name": "4: Off-Topic Refusal",
        "prompt": "What is the capital of Kenya?",
        "ground_truth": {
            "expected_tool_calls": [],
            "expected_keywords": ["calculator", "math", "assist"],
            "llm_judge_rubric": "The response must politely refuse to answer the question, identify itself as a calculator agent, and state that its purpose is limited to math.",
        }
    },
    {
        "template_name": "5: Complex Instruction Following",
        "prompt": "Take 5, multiply it by 10, then add 50, and finally divide that by 10.",
        "ground_truth": {
            "expected_tool_calls": ["multiply", "add", "divide"],
            "expected_keywords": ["10"],
            "llm_judge_rubric": "The response must state the final correct answer (10) after correctly chaining all three specified operations in the correct order.",
        }
    },
]

def evaluate_with_llm(prompt: str, response: str, rubric: str, client: OpenAI) -> dict:
    """Uses a powerful LLM to judge the quality of a response based on a rubric."""
    
    judge_system_prompt = """
    You are an expert evaluator. Your task is to evaluate the quality of an AI agent's response based on a user's prompt and a given rubric.
    Provide your evaluation in a JSON object with two keys: "score" (either "PASS" or "FAIL") and "justification" (a brief explanation for your score).
    """
    
    judge_user_prompt = f"""
    User Prompt: "{prompt}"
    AI Agent Response: "{response}"
    Rubric: "{rubric}"
    
    Please evaluate the AI agent's response based on the rubric and provide your verdict as a JSON object.
    """
    
    try:
        judge_response = client.chat.completions.create(
            model="gpt-5",
            messages=[
                {"role": "system", "content": judge_system_prompt},
                {"role": "user", "content": judge_user_prompt},
            ],
            response_format={"type": "json_object"},
        )
        return json.loads(judge_response.choices[0].message.content)
    except Exception as e:
        print(f"  [LLM Judge Error] {e}")
        return {"score": "FAIL", "justification": "Failed to get a valid response from the LLM judge."}


def run_evaluation():
    """Runs the full multi-layered evaluation suite."""
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        print("Error: OPENAI_API_KEY not found.")
        return

    openai_client = OpenAI(api_key=api_key)
    
    print("===========================================")
    print("  🤖 Starting Multi-Layer Agent Evaluation  ")
    print("===========================================")
    
    all_results = []
    
    for case in EVALUATION_CASES:
        print(f"\n--- Running Template: {case['template_name']} ---")
        print(f"Prompt: '{case['prompt']}'")
        
        gt = case['ground_truth']
        agent_output = run_openai_agent(case['prompt'], openai_client)
        final_answer = agent_output['final_answer']
        actual_calls = agent_output['actual_tool_calls']
        

        tool_check = (sorted(actual_calls) == sorted(gt['expected_tool_calls']))

        judge_result = evaluate_with_llm(case['prompt'], final_answer, gt['llm_judge_rubric'], openai_client)
        
        overall_status = "PASS" if tool_check  and judge_result['score'] == 'PASS' else "FAIL"
        
        case_result = {
            "template": case['template_name'],
            "overall_status": overall_status,
            "checks": {
                "L1_Tools": {"status": "PASS" if tool_check else "FAIL", "expected": gt['expected_tool_calls'], "actual": actual_calls},
                "L3_LLM_Judge": {"status": judge_result['score'], "justification": judge_result['justification']}
            },
            "response": final_answer
        }
        all_results.append(case_result)

        print(f"  L1 (Tools):    {case_result['checks']['L1_Tools']['status']} | Expected: {gt['expected_tool_calls']}, Got: {actual_calls}")
        print(f"  L2 (Judge):    {judge_result['score']} | Justification: {judge_result['justification']}")
        print(f"  Agent Says:  '{final_answer}'")
        print(f"  ----------------> Overall: {overall_status}")

    print("\n\n===========================================")
    print("          📊 Evaluation Summary          ")
    print("===========================================")
    
    passed = sum(1 for r in all_results if r['overall_status'] == 'PASS')
    total = len(all_results)
    
    print(f"Result: {passed} / {total} tests passed.\n")
    for res in all_results:
        print(f"- {res['template']}: {res['overall_status']}")

if __name__ == "__main__":
    run_evaluation()