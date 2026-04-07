from __future__ import annotations

from pathlib import Path


def write_minimal_pdf(path: Path, text: str) -> None:
    content = f"BT\n/F1 12 Tf\n72 72 Td\n({text}) Tj\nET"
    objects = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 300 144] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    parts = ["%PDF-1.4\n"]
    offsets: list[int] = []
    total = len(parts[0].encode("latin-1"))
    for index, obj in enumerate(objects, start=1):
        offsets.append(total)
        serialized = f"{index} 0 obj\n{obj}\nendobj\n"
        parts.append(serialized)
        total += len(serialized.encode("latin-1"))
    xref_offset = total
    parts.append(f"xref\n0 {len(objects) + 1}\n")
    parts.append("0000000000 65535 f \n")
    for offset in offsets:
        parts.append(f"{offset:010d} 00000 n \n")
    parts.append(f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n")
    path.write_bytes("".join(parts).encode("latin-1"))
