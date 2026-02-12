# AMD-agent-and-verification

```python
import torch
import json
import re
from transformers import AutoModelForCausalLM, AutoTokenizer

# ==========================================
# 1. CPU SETUP
# ==========================================
MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct" 

print(f"--- LOADING DEBUG MODEL: {MODEL_NAME} ---")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32,
    device_map="cpu",
    trust_remote_code=True
)

def generate_text(prompt, max_tokens=256):
    inputs = tokenizer(prompt, return_tensors="pt").to("cpu")
    outputs = model.generate(**inputs, max_new_tokens=max_tokens, temperature=0.6) # Lower temp = more stable
    return tokenizer.decode(outputs[0], skip_special_tokens=True)

# ==========================================
# 2. ROBUST Q-AGENT
# ==========================================
def q_agent_generate(topic):
# CHANGE THE PROMPT EXAMPLE TO THIS:
    prompt = f"""<|im_start|>system
You are a backend API.
<|im_end|>
<|im_start|>user
Generate a multiple-choice question about "{topic}".
Return JSON ONLY.

Example format:
{{
  "question": "Which algorithm is used for classification?",
  "options": {{"A": "K-Means", "B": "Random Forest", "C": "PCA", "D": "Apriori"}},
  "answer": "B"
}}
<|im_end|>
<|im_start|>assistant
"""
    response = generate_text(prompt)
    
    # --- DEBUG: Print what the model actually said ---
    print(f"\n[DEBUG] Raw Model Output:\n{response}\n[DEBUG END]\n")

    # --- FIX: SPLIT LOGIC ---
    # 1. Ignore the prompt. Only look at what comes AFTER "assistant"
    # (This removes the "Example" JSON so the regex doesn't get confused)
    try:
        clean_text = response.split("assistant")[-1] 
    except:
        clean_text = response

    # 2. Extract JSON from the clean part
    match = re.search(r"\{.*\}", clean_text, re.DOTALL)
    
    if match:
        json_str = match.group(0)
        try:
            return json.loads(json_str)
        except json.JSONDecodeError:
            print(" Found JSON, but syntax was wrong.")
            return None
    else:
        print(" Could not find any JSON object in output.")
        return None

# ==========================================
# 3. A-AGENT
# ==========================================
def a_agent_answer(q_data):
    # Handle case where answer includes text like "B: To predict..."
    correct_char = q_data['answer'][0] # Take just the first letter

    q_text = q_data['question']
    opts = q_data['options']
    
    prompt = f"""<|im_start|>system
You are a student.
<|im_end|>
<|im_start|>user
Question: {q_text}
A) {opts['A']}
B) {opts['B']}
C) {opts['C']}
D) {opts['D']}

Think step-by-step. output the answer letter inside brackets, like [A].
<|im_end|>
<|im_start|>assistant
"""
    response = generate_text(prompt, max_tokens=150)
    match = re.search(r"\[([A-D])\]", response)
    if match:
        return match.group(1)
    return "C"

# ==========================================
# 4. THE ARENA LOOP
# ==========================================
TOPIC = "Machine Learning"
print(f"\n STARTING DEBUG BATTLE: {TOPIC} ")

# Run just 1 round to test
q_data = q_agent_generate(TOPIC)

if q_data:
    print(f" JSON PARSED SUCCESSFULLY!")
    print(f"Q: {q_data['question']}")
    
    prediction = a_agent_answer(q_data)
    
    # Robust comparison (Handle "A" vs "A: Text")
    correct_answer = q_data['answer'][0].upper()
    prediction = prediction.upper()
    
    print(f" Prediction: [{prediction}] vs Correct: [{correct_answer}]")
    
    if prediction == correct_answer:
        print(" A-Agent WIN!")
    else:
        print(" A-Agent LOSS")
else:
    print(" JSON Extraction Failed. Check the [DEBUG] output above.")
```



Here is a clear explanation of how your system works, from the code logic to the way the two agents "battle" each other.

### The System Architecture

Your code creates a **closed-loop evaluation system**. Instead of a human checking if the AI is right, you have two different AI "personalities" checking each other.

#### 1. The Q-Agent (The Questioner)

* **Role**: Acts as a teacher or a "backend API".
* **The Prompt**: It uses **One-Shot Prompting**, which means you provide an "Example Format" to show the AI exactly how the JSON should look.
* **The Output**: It generates a JSON object containing the `question`, `options`, and the `answer`. In this stage, the Q-Agent **defines the truth** for this specific round.

#### 2. The A-Agent (The Answerer)

* **Role**: Acts as a student taking a test.
* **The Process**: It receives the question and options but **never sees the correct answer** from the Q-Agent.
* **The Logic**: It uses **Chain-of-Thought (CoT)** reasoning by being told to "Think step-by-step". This forces the model to calculate the answer before committing to a letter.

#### 3. The Judge (The Arena Loop)

* **The Comparison**: The code pulls the `answer` from the Q-Agent's JSON and the `prediction` from the A-Agent's response.
* **The Result**: If they match, it’s a **WIN**; if not, it’s a **LOSS**.

---

###  Important Concepts

* **Agreement vs. Truth**: As you noted, if both agents are wrong in the same way, the system sees it as "Correct". This is why using larger models (like the **70B Llama-3** on the **AMD MI300X**) is vital—they have more "world knowledge" and are much less likely to agree on a factual lie.
* **Reinforcement Learning (RL) Ready**: This setup is the foundation for RL. In a full RL setup, you would use this "WIN/LOSS" signal as a **Reward**. You would "reward" the A-Agent for matching the truth and "reward" the Q-Agent for creating questions that are hard but fair.
* **Zero-Cost Evaluation**: This pipeline allows you to test thousands of questions without a human ever having to grade them.

###  Next Steps for You

Since your logic is now verified on your CPU, you are ready to:

1. **Scale Up**: Switch to the **MI300X GPU** to run much smarter models.
2. **Fine-Tune**: Use **Unsloth** to actually train the agents to get better at their specific roles.
