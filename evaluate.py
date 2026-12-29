import json
import time
from src.rag import answer_question, generate_answer


def check_retrieval(sources, expected_source, expected_page):
    """Return True if the expected (file, page) appears in the retrieved chunks."""
    if expected_source is None:
        return True  # trap question (no source expected)
    for s in sources:
        if s["source"] == expected_source and s["page"] == expected_page:
            return True
    return False


def judge_answer(question, expected_answer, actual_answer):
    """Use Gemini as a strict judge to score whether the answer is accurate (PASS/FAIL)."""
    judge_prompt = (
        f"Question: {question}\n"
        f"Expected Answer: {expected_answer}\n"
        f"Actual Answer: {actual_answer}\n\n"
        "Does the Actual Answer match the meaning of the Expected Answer without making up facts? "
        "Reply with ONLY one word: PASS or FAIL."
    )
    verdict = generate_answer(
        judge_prompt,
        system_instruction="You are a strict grading assistant. Reply ONLY with PASS or FAIL.",
    ).strip().upper()
    return "PASS" in verdict


def run_evaluation(dataset_path="evaluation_question.json"):
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    retrieval_hits = 0
    retrieval_total = 0
    answer_passes = 0

    print(f"Running evaluation on {len(dataset)} questions...\n")

    for i, item in enumerate(dataset, start=1):
        q = item["question"]
        result = answer_question(q, k=4)
        actual = result["answer"]

        # 1. Check retrieval hit rate (only for questions that exist in the PDFs)
        hit = check_retrieval(result["sources"], item["expected_source"], item["expected_page"])
        if item["expected_source"] is not None:
            retrieval_total += 1
            if hit:
                retrieval_hits += 1

        # 2. Grade the generated answer
        passed = judge_answer(q, item["expected_answer"], actual)
        if passed:
            answer_passes += 1

        status = "PASS" if passed else "FAIL"
        print(f"[{i}/{len(dataset)}] {status} | Retrieval Hit: {hit} | Q: {q[:55]}...")

        time.sleep(3)  # small pause so we stay comfortably inside free-tier rate limits

    # Print final summary numbers for your README & resume
    hit_rate = (retrieval_hits / retrieval_total * 100) if retrieval_total else 0
    acc_rate = (answer_passes / len(dataset) * 100) if dataset else 0

    print("\n=== EVALUATION SUMMARY ===")
    print(f"Retrieval Hit Rate (@k=4): {retrieval_hits}/{retrieval_total} ({hit_rate:.1f}%)")
    print(f"Answer Accuracy / Faithfulness: {answer_passes}/{len(dataset)} ({acc_rate:.1f}%)")


if __name__ == "__main__":
    run_evaluation()