import json
from pathlib import Path

DATASET_PATH = Path("dataset.jsonl")
VALID_ROLES = {"system", "user", "assistant"}


def validate_dataset(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"File '{path}' tidak ditemukan.")

    total_rows = 0
    errors = []

    with path.open("r", encoding="utf-8") as f:
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue

            total_rows += 1
            try:
                data = json.loads(line)
            except json.JSONDecodeError as e:
                errors.append(f"Baris {line_num}: Format JSON rusak ({e})")
                continue

            messages = data.get("messages")
            if not isinstance(messages, list) or len(messages) < 2:
                errors.append(f"Baris {line_num}: Key 'messages' harus berupa list minimal 2 item.")
                continue

            for idx, msg in enumerate(messages):
                role = msg.get("role")
                content = msg.get("content")
                if role not in VALID_ROLES:
                    errors.append(f"Baris {line_num} pesan ke-{idx + 1}: Role '{role}' tidak valid.")
                if not isinstance(content, str) or not content.strip():
                    errors.append(f"Baris {line_num} pesan ke-{idx + 1}: 'content' kosong atau bukan teks.")

    if errors:
        print(f"Ditemukan {len(errors)} error pada {path}:")
        for err in errors:
            print(f" - {err}")
    else:
        print(f"AMAN! Total {total_rows} skenario di '{path}' valid dan siap ditraining.")


if __name__ == "__main__":
    validate_dataset(DATASET_PATH)