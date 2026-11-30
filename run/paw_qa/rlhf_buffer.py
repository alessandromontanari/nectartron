#!/usr/bin/env python3
"""
RLHF Experience Buffer for PAW QA system.

Stores user interactions (questions, contexts, answers) for later
reinforcement learning fine-tuning of the LoRA adapter.

Usage:
    buffer = RLHFBuffer()
    buffer.store_interaction(question, context, answer, reward=None, correct_answer=None)
    entries = buffer.load_entries(limit=100)
"""

import json
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional, Union
import logging

logger = logging.getLogger(__name__)


class RLHFBuffer:
    """Stores Q&A interactions for RLHF training.
    
    Each entry contains:
    - timestamp: When the interaction occurred
    - question: The user's question
    - context: The retrieved context (from CSV)
    - answer: The model's generated answer
    - reward: Optional explicit reward (0.0-1.0)
    - correct_answer: Optional ground truth (for DPO)
    - user_feedback: Optional text feedback
    """

    def __init__(self, buffer_path: Union[str, Path] = "./data/rlhf_experiences.jsonl"):
        """Initialize the RLHF buffer.
        
        Args:
            buffer_path: Path to the JSONL file storing interactions
        """
        self.buffer_path = Path(buffer_path)
        self.buffer_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Ensure file exists
        if not self.buffer_path.exists():
            self.buffer_path.touch()
            logger.info(f"Created RLHF buffer at {self.buffer_path}")

    def store_interaction(
        self,
        question: str,
        context: str,
        answer: str,
        reward: Optional[float] = None,
        correct_answer: Optional[str] = None,
        user_feedback: Optional[str] = None,
        metadata: Optional[Dict] = None
    ) -> None:
        """Store a single user interaction.
        
        Args:
            question: The user's question
            context: The retrieved context used to generate the answer
            answer: The model's generated answer
            reward: Optional reward score (0.0-1.0)
            correct_answer: Optional ground truth answer (for DPO training)
            user_feedback: Optional text feedback from user
            metadata: Additional metadata to store
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "question": question,
            "context": context,
            "answer": answer,
            "reward": reward,
            "correct_answer": correct_answer,
            "user_feedback": user_feedback,
            "metadata": metadata or {}
        }

        try:
            with open(self.buffer_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            logger.debug(f"Stored RLHF interaction: {question[:50]}...")
        except Exception as e:
            logger.error(f"Failed to store RLHF interaction: {e}")
            raise

    def load_entries(self, limit: Optional[int] = None) -> List[Dict]:
        """Load entries from the buffer.
        
        Args:
            limit: Maximum number of entries to load (None for all)
            
        Returns:
            List of interaction dictionaries
        """
        entries = []
        
        if not self.buffer_path.exists():
            return entries

        try:
            with open(self.buffer_path, "r", encoding="utf-8") as f:
                for i, line in enumerate(f):
                    if limit and i >= limit:
                        break
                    line = line.strip()
                    if line:
                        try:
                            entries.append(json.loads(line))
                        except json.JSONDecodeError as e:
                            logger.warning(f"Skipping malformed line {i+1}: {e}")
        except Exception as e:
            logger.error(f"Failed to load RLHF buffer: {e}")
            raise

        return entries

    def get_entry_count(self) -> int:
        """Get the total number of stored interactions."""
        if not self.buffer_path.exists():
            return 0
        
        count = 0
        with open(self.buffer_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    count += 1
        return count

    def clear(self) -> None:
        """Clear all entries from the buffer."""
        self.buffer_path.write_text("")
        logger.info(f"Cleared RLHF buffer at {self.buffer_path}")

    def get_entries_with_feedback(self) -> List[Dict]:
        """Get only entries that have explicit feedback (reward or correct_answer)."""
        entries = self.load_entries()
        return [e for e in entries if e.get("reward") is not None or e.get("correct_answer") is not None]

    def get_entries_without_feedback(self) -> List[Dict]:
        """Get entries without explicit feedback (for labeling)."""
        entries = self.load_entries()
        return [e for e in entries if e.get("reward") is None and e.get("correct_answer") is None]


# Global buffer instance (optional, for convenience)
_default_buffer = None


def get_default_buffer(buffer_path: Union[str, Path] = "./data/rlhf_experiences.jsonl") -> RLHFBuffer:
    """Get or create the default RLHF buffer instance."""
    global _default_buffer
    if _default_buffer is None:
        _default_buffer = RLHFBuffer(buffer_path)
    return _default_buffer
