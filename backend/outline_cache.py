import json
import os
from typing import Dict, Optional

class OutlineCache:
    """Stores the finished outline of each course in a JSON file, to avoid generating it again"""
    
    def __init__(self, path: str):
        self.path = path
    
    def get(self, course_title: str, fingerprint: str) -> Optional[str]:
        """Get a course's saved outline, or None if there is none for this fingerprint"""
        entry = self._load().get(course_title)
        if isinstance(entry, dict) and entry.get("fingerprint") == fingerprint:
            answer = entry.get("answer")
            return answer if isinstance(answer, str) else None
        return None
    
    def save(self, course_title: str, fingerprint: str, answer: str):
        """Save a course's outline, replacing any earlier one"""
        entries = self._load()
        entries[course_title] = {"fingerprint": fingerprint, "answer": answer}
        try:
            # Write to a second file first, so a crash can't leave a half-written cache
            temp_path = f"{self.path}.tmp"
            with open(temp_path, "w", encoding="utf-8") as file:
                json.dump(entries, file, indent=2)
            os.replace(temp_path, self.path)
        except OSError as e:
            print(f"Error saving outline cache: {e}")
    
    def _load(self) -> Dict:
        """Read all entries, treating a missing or damaged file as empty"""
        try:
            with open(self.path, encoding="utf-8") as file:
                entries = json.load(file)
            return entries if isinstance(entries, dict) else {}
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as e:
            print(f"Error reading outline cache: {e}")
            return {}
