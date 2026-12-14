
import regex

from llmforge.core.document import Document
from llmforge.core.stage import ProcessingStage


class SpecialTokenDetector(ProcessingStage):
    """
    Detects special patterns and replaces them with unique placeholders.

    Default behavior:
        URL      -> <URL_0>, <URL_1>, ...
        EMAIL    -> <EMAIL_0>, <EMAIL_1>, ...
        USER     -> <USER_0>, <USER_1>, ...
        HASHTAG  -> <HASHTAG_0>, <HASHTAG_1>, ...
        EMOJI    -> <EMOJI_0>, <EMOJI_1>, ...

    Original text and replacement information are stored in metadata.
    """

    PATTERNS = [
        (
            "URL",
            regex.compile(r"""(?i)\b(?:https?://|www\.)[^\s<>"']+"""),
        ),
        (
            "EMAIL",
            regex.compile(
                r"(?i)\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b"
            ),
        ),
        (
            "USER",
            regex.compile(r"(?<![\w@])@[\p{L}\p{N}_]{1,30}"),
        ),
        (
            "HASHTAG",
            regex.compile(r"(?<![\w#])#[\p{L}\p{N}_]+"),
        ),
    ]

    EMOJI_PATTERN = regex.compile(
        r"(?:"
        r"\p{Extended_Pictographic}"
        r"(?:\uFE0F|\uFE0E)?"
        r"(?:\p{Emoji_Modifier})?"
        r"(?:\u200D\p{Extended_Pictographic}"
        r"(?:\uFE0F|\uFE0E)?"
        r"(?:\p{Emoji_Modifier})?)*"
        r"|"
        r"\p{Regional_Indicator}{2}"
        r"|"
        r"[0-9#*]\uFE0F?\u20E3"
        r")"
    )

    def process(self, document: Document) -> Document:
        # Prevent accidental reprocessing of an already processed document.
        if document.metadata.get("special_token_detector_applied"):
            return document

        raw_text = document.text
        detected = []
        counters = {}

        # Detect URLs, emails, usernames and hashtags.
        for token_type, pattern in self.PATTERNS:
            for match in pattern.finditer(raw_text):
                detected.append({
                    "type": token_type,
                    "value": match.group(),
                    "start": match.start(),
                    "end": match.end(),
                })

        # Detect emojis.
        for match in self.EMOJI_PATTERN.finditer(raw_text):
            value = match.group().strip()

            if not value:
                continue

            start = match.start()
            end = start + len(value)

            detected.append({
                "type": "EMOJI",
                "value": value,
                "start": start,
                "end": end,
            })
            detected.append({
                "type": "EMOJI",
                "value": match.group(),
                "start": match.start(),
                "end": match.end(),
            })

        # Sort by original position.
        detected.sort(key=lambda item: (item["start"], item["end"]))

        # Remove overlapping detections.
        non_overlapping = []
        last_end = -1

        for item in detected:
            if item["start"] < last_end:
                continue

            non_overlapping.append(item)
            last_end = item["end"]

        replacement_map = {}

        # Generate unique placeholders.
        for item in non_overlapping:
            token_type = item["type"]
            index = counters.get(token_type, 0)

            placeholder = f"<{token_type}_{index}>"

            # Avoid collisions with text already in the input.
            while placeholder in raw_text:
                index += 1
                placeholder = f"<{token_type}_{index}>"

            counters[token_type] = index + 1

            item["placeholder"] = placeholder
            replacement_map[placeholder] = item["value"]

        # Apply replacements from right to left.
        processed_text = raw_text

        for item in reversed(non_overlapping):
            processed_text = (
                processed_text[:item["start"]]
                + item["placeholder"]
                + processed_text[item["end"]:]
            )

        # Store original and transformed data.
        document.metadata["raw_text"] = raw_text
        document.metadata["special_tokens"] = non_overlapping
        document.metadata["replacement_map"] = replacement_map
        document.metadata["special_token_detector_applied"] = True

        document.text = processed_text

        return document

    @staticmethod
    def restore_text(document: Document) -> str:
        """
        Return the original text saved before preprocessing.
        """
        return document.metadata.get("raw_text", document.text)
