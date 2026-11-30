#!/usr/bin/env python3
"""
Usage:
    python -m run.paw_qa.run_db_qa
"""

import argparse
import re
import logging

import pandas as pd

import programasweights as paw

from utils.clean_data import render_context
from run.paw_qa.rlhf_buffer import RLHFBuffer
from glob import glob

# --- MUST match make_training_set.py exactly ---------------------------
CONTEXT_PREFIX = "Context:"
QUESTION_PREFIX = "Question:"
EXCLUDED_COLUMNS = {"Message ID"}
MAX_FIELD_CHARS = 300


# TODO: check and use this

# -----------------------------------------------------------------------------

RUN_ID_RE = re.compile(r"run\s*#?\s*(\d+)", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z0-9]+")
SEARCH_STOPWORDS = {
    "what", "when", "where", "which", "who", "whose", "whom", "how",
    "was", "were", "the", "for", "from", "about", "give", "tell",
    "does", "did", "this", "that", "with", "run", "runs", "used",
    "please", "many", "much",
}

logger = logging.getLogger(__name__)


class RunDatabase:
    """Retrieval layer over the runs CSV. Reads with pandas exactly like
    make_training_set.py, so cell rendering is identical. Swap for SQL when the lookup
    logic outgrows a linear scan."""

    def __init__(self, csv_path):
        df = pd.read_csv(csv_path)
        if df.empty:
            raise SystemExit(f"{csv_path}: no rows found")
        self.rows = [row for _, row in df.iterrows()]
        self._common_tokens = None
        print(f"Loaded {len(self.rows)} runs")

    @staticmethod
    def _tokens(text: str) -> set:
        return set(TOKEN_RE.findall(text.lower()))

    def common_tokens(self) -> set:
        """Terms present in every row (lazily computed) — non-discriminative."""
        if self._common_tokens is None:
            rows = iter(self.rows)
            common = self._tokens(render_context(next(rows)))
            for row in rows:
                common &= self._tokens(render_context(row))
            self._common_tokens = common
        return self._common_tokens

    def find_run(self, run_id: int):
        """Row whose any cell mentions this run number ('Run #N: ...')."""
        for row in self.rows:
            for value in row:
                m = RUN_ID_RE.search(str(value))
                if m and int(m.group(1)) == run_id:
                    return row
        return None

    def search(self, terms, max_rows=3):
        """Rows whose context contains ALL terms (case-insensitive)."""
        hits = []
        for row in self.rows:
            text = render_context(row).lower()
            if all(t in text for t in terms):
                hits.append(row)
                if len(hits) >= max_rows:
                    break
        return hits

    def retrieve(self, question: str, max_rows=3):
        """Best-effort retrieval: run-ID match first, keyword search second."""
        m = RUN_ID_RE.search(question)
        if m:
            row = self.find_run(int(m.group(1)))
            if row is not None:
                return [row]
        common = self.common_tokens()
        tokens = [
            t for t in TOKEN_RE.findall(question.lower())
            if len(t) >= 4 and t not in SEARCH_STOPWORDS and t not in common
        ]
        if tokens:
            return self.search(tokens, max_rows=max_rows)
        return []


class PawRunQA:
    """Retrieval + PAW program call. Loads the program once, then serves."""

    def __init__(self, csv_path, program_id, offline=True, rlhf_buffer_path=None):
        self.db = RunDatabase(csv_path)
        self.fn = paw.function(program_id, offline=offline)
        self.max_rows = 3
        
        # Initialize RLHF buffer for storing interactions
        self.rlhf_buffer = RLHFBuffer(rlhf_buffer_path) if rlhf_buffer_path else None

    def store_interaction(self, question: str, context: str, answer: str) -> None:
        """Store an interaction in the RLHF buffer for later fine-tuning.
        
        Args:
            question: The user's question
            context: The retrieved context
            answer: The model's generated answer
        """
        if self.rlhf_buffer:
            self.rlhf_buffer.store_interaction(
                question=question,
                context=context,
                answer=answer
            )

    def ask(self, question: str):
        rows = self.db.retrieve(question, max_rows=self.max_rows)
        if not rows:
            return "I could not find a matching run in the database."
        context = "\n".join(render_context(r) for r in rows)
        user_input = f"{CONTEXT_PREFIX} {context}\n{QUESTION_PREFIX} {question.strip()}"

        # Generate answer
        answer = self.fn(user_input)
        
        # Store interaction for RLHF (if buffer is initialized)
        self.store_interaction(question, context, answer)
        
        return answer

    def ask_with_feedback(self, question: str):
        """Interactive mode with explicit user feedback for RLHF.
        
        Asks the user if the answer is correct and stores feedback.
        """
        rows = self.db.retrieve(question, max_rows=self.max_rows)
        if not rows:
            answer = "I could not find a matching run in the database."
            print(answer)
            return answer
            
        context = "\n".join(render_context(r) for r in rows)
        user_input = f"{CONTEXT_PREFIX} {context}\n{QUESTION_PREFIX} {question.strip()}"
        answer = self.fn(user_input)
        
        print(f"\nAnswer: {answer}")
        
        # Get user feedback
        print("\nWas this answer correct? (y/n)")
        try:
            feedback = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            feedback = ""
        
        if feedback == 'y':
            # Correct answer
            reward = 1.0
            correct_answer = answer
        elif feedback == 'n':
            # Incorrect - get correct answer
            print("Please provide the correct answer:")
            try:
                correct_answer = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                correct_answer = None
            reward = 0.0
        else:
            # No explicit feedback
            reward = None
            correct_answer = None
        
        # Store interaction with feedback
        if self.rlhf_buffer:
            self.rlhf_buffer.store_interaction(
                question=question,
                context=context,
                answer=answer,
                reward=reward,
                correct_answer=correct_answer,
                user_feedback=feedback
            )
        
        return answer





def qa_main():
    parser = argparse.ArgumentParser(
        description="Ask questions about your runs database via the PAW program")
    parser.add_argument("--csv", required=False, 
                        default="./data/extracted_entries.csv",
                        help="Database CSV, one row per run")
    parser.add_argument("--program-id", required=False, 
                        default="e10d624883881b775f75", 
                        help="PAW program ID (swapped adapter)")
    parser.add_argument("--online", action="store_true",
                        help="Allow network access (default: fully offline)")
    parser.add_argument("--feedback", action="store_true",
                        help="Enable feedback mode for RLHF data collection")
    parser.add_argument("--rlhf-buffer", default="./data/rlhf_experiences.jsonl",
                        help="Path to RLHF experience buffer (default: ./data/rlhf_experiences.jsonl)")
    args = parser.parse_args()

    setup = input("'Interactive QA' or 'statistics' mode? Leave empty for the first: ")

    if setup == "":
        setup = 'Interactive QA'

    if setup == 'Interactive QA':
        qa = PawRunQA(args.csv, args.program_id, offline=not args.online, 
                    rlhf_buffer_path=args.rlhf_buffer)
        
        if args.feedback:
            print("Interactive QA with FEEDBACK mode — empty line or Ctrl-C/Ctrl-D to quit.")
            print("After each answer, you'll be asked if it's correct for RLHF training.")
            while True:
                try:
                    question = input("\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not question:
                    break
                qa.ask_with_feedback(question)
        else:
            print("Interactive QA — empty line or Ctrl-C/Ctrl-D to quit.")
            print(f"RLHF buffer: {'enabled' if qa.rlhf_buffer else 'disabled'}")
            while True:
                try:
                    question = input("\n> ").strip()
                except (EOFError, KeyboardInterrupt):
                    break
                if not question:
                    break
                print(qa.ask(question))

    elif setup == 'statistics':
        print("statistics — empty line or Ctrl-C/Ctrl-D to quit.")
        while True:
            try:
                from run.statistics_w_paw.count_entries import count_number_of_entries
                available_stats = glob("./run/statistics_w_paw/*")
                print("Here the available functions: ")
                for ii, stat_program in enumerate(available_stats):
                    print(ii, stat_program)
                chosen_stat_index = int(input("Please choose the corresponding index: "))
                chosen_stat = available_stats[chosen_stat_index]
                if "count" in chosen_stat:
                    csv_path = "./data/extracted_entries.csv"
                    input_string = input("String to filter: ")
                    column_name = input("Column to be filtered: ")
                    print(count_number_of_entries(csv_path=csv_path, column_name=column_name, input_string=input_string))
            except (EOFError, KeyboardInterrupt):
                break

    else:
        raise ValueError("Only 'Interactive QA' or 'statistics' are available...")

if __name__ == "__main__":
    
    qa_main()