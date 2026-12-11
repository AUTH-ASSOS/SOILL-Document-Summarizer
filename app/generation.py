from transformers import StoppingCriteriaList
from models import get_model_and_tokenizer, VRAMSafetyStoppingCriteria

def generate_synthesis(cleaned_texts: list[str], file_names: list[str]) -> str:
    """Runs model generation and returns the complete text output as a string."""
    tokenizer, model = get_model_and_tokenizer()

    combined_docs = ""
    for idx, (fname, ctext) in enumerate(zip(file_names, cleaned_texts), start=1):
        combined_docs += f"--- REVIEW #{idx} ({fname}) ---\n{ctext}\n\n"

    MAX_TOTAL_CHARACTERS = 16000
    if len(combined_docs) > MAX_TOTAL_CHARACTERS:
        combined_docs = combined_docs[:MAX_TOTAL_CHARACTERS] + "\n\n[TRUNCATED DUE TO LENGTH CONSTRAINTS]"

    system_instructions = (
        "You are a review analyst. Synthesize the provided set of reviews into a single structured report. "
        "You must identify:\n"
        "- Overall Consensus (General verdict across the group)\n"
        "- Common Likes (Elements praised by multiple reviewers)\n"
        "- Common Dislikes (Elements criticized by multiple reviewers)\n"
        "- Key Disagreements (Where reviewers had opposing views)\n"
        "- Key Agreements (Where reviewers had common views)"
    )

    user_prompt = f"Analyze and summarize these {len(cleaned_texts)} reviews:\n\n{combined_docs}"
    messages = [
        {"role": "system", "content": system_instructions},
        {"role": "user", "content": user_prompt}
    ]

    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    vram_stop_criteria = StoppingCriteriaList([
        VRAMSafetyStoppingCriteria(memory_threshold_percent=0.95)
    ])

    generation_kwargs = dict(
        **inputs,
        max_new_tokens=4096,
        do_sample=True,
        temperature=0.1,
        top_p=0.9,
        repetition_penalty=1.1,
        stopping_criteria=vram_stop_criteria
    )

    # Standard synchronous generation
    outputs = model.generate(**generation_kwargs)
    
    # Decode only generated tokens (excluding prompt)
    input_length = inputs.input_ids.shape[1]
    generated_tokens = outputs[0][input_length:]
    
    return tokenizer.decode(generated_tokens, skip_special_tokens=True)
