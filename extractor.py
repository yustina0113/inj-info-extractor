Python
import argparse
import csv
import json
import os
import re
from pathlib import Path
from typing import Literal, Optional

import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv
from openai import OpenAI
from pydantic import BaseModel, Field

load_dotenv()


class DrugPreparationInfo(BaseModel):
    """주사제/조제 정보 추출 스키마"""

    source_url: str = Field(description="분석 대상 원본 URL")
    drug_name: Optional[str] = Field(default=None, description="문서에서 확인된 의약품명/제품명")

    # 1. 투여경로
    administration_routes: list[str] = Field(
        default_factory=list,
        description="투여경로 목록 (예: 정맥주사, 정맥점적주사, 근육주사, 피하주사 등)",
    )
    administration_route_detail: str = Field(
        default="원문에서 확인되지 않음",
        description="투여경로 관련 세부 사항 및 주의사항",
    )

    # 2. 재구성(용해) 및 희석
    reconstitution_required: Literal["예", "아니오", "확인불가"] = Field(
        default="확인불가",
        description="분말/동결건조제 등의 재구성(용해) 필요 여부",
    )
    reconstitution_solvent: Optional[str] = Field(
        default=None,
        description="재구성 시 사용하는 용매 종류 (예: 주사용수, 생리식염주사액 등)",
    )
    reconstitution_volume: Optional[str] = Field(
        default=None,
        description="재구성 시 넣어야 하는 용매의 양/농도 (예: 바이알당 10 mL, 최종농도 50 mg/mL 등)",
    )
    dilution_required_after_reconstitution: Literal["예", "아니오", "확인불가"] = Field(
        default="확인불가",
        description="재구성 후 추가 희석 필요 여부",
    )
    dilution_detail: str = Field(
        default="원문에서 확인되지 않음",
        description="희석 용매, 희석 배수/양, 최종 농도 등 희석 절차 상세",
    )

    # 3. 필터 사용 여부
    filter_required: Literal["예", "아니오", "조건부", "확인불가"] = Field(
        default="확인불가",
        description="투여 시 필터(인라인 필터, 필터 니들 등) 사용 여부",
    )
    filter_detail: str = Field(
        default="원문에서 확인되지 않음",
        description="권장 기공 크기(예: 0.22 μm, 5 μm), 사용/금지 조건 등 필터 상세",
    )

    # 4. 차광 여부
    light_protection_required: Literal["예", "아니오", "조건부", "확인불가"] = Field(
        default="확인불가",
        description="차광 필요 여부 (조제 중, 희석 후, 투여 중 등 단계 구분 포함)",
    )
    light_protection_detail: str = Field(
        default="원문에서 확인되지 않음",
        description="차광이 필요한 시점, 차광 방법, 차광 시 안정성/유효기간 등 상세",
    )

    evidence_quotes: list[str] = Field(
        default_factory=list,
        description="판단 근거가 된 원문 문장 발췌 (최대 5개)",
    )


def fetch_clean_text(url: str, max_chars: int = 35000) -> str:
    """URL에서 불필요한 태그를 제거하고 본문 텍스트를 추출합니다."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }
    response = requests.get(url, headers=headers, timeout=20)
    response.raise_for_status()
    response.encoding = response.apparent_encoding or "utf-8"

    soup = BeautifulSoup(response.text, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "header", "footer", "nav"]):
        tag.decompose()

    # 표(table) 내용을 읽기 쉬운 텍스트로 변환
    for table in soup.find_all("table"):
        rows_text = []
        for tr in table.find_all("tr"):
            cells = [re.sub(r"\s+", " ", td.get_text(" ", strip=True)) for td in tr.find_all(["th", "td"])]
            if any(cells):
                rows_text.append(" | ".join(cells))
        if rows_text:
            table.replace_with("\n[표]\n" + "\n".join(rows_text) + "\n[/표]\n")

    raw_text = soup.get_text("\n", strip=True)
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in raw_text.splitlines()]
    lines = [line for line in lines if line]
    cleaned = "\n".join(lines)

    return cleaned[:max_chars]


def extract_drug_info(url: str, model: str = "gpt-4o-mini") -> DrugPreparationInfo:
    """크롤링한 텍스트에서 4가지 조제·투여 항목을 구조화하여 추출합니다."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise EnvironmentError("OPENAI_API_KEY 환경 변수가 설정되지 않았습니다. .env 파일을 확인하세요.")

    text = fetch_clean_text(url)
    client = OpenAI(api_key=api_key)

    system_prompt = (
        "당신은 의약품 허가사항 및 조제 매뉴얼에서 투여·조제 정보를 정확히 추출하는 분석가입니다.\n"
        "제공된 웹페이지 텍스트에 명시된 사실만 근거로 작성하고, 추측하거나 지어내지 마세요.\n"
        "명시되지 않은 항목은 '확인불가' 또는 '원문에서 확인되지 않음'으로 표시하세요.\n"
        "특히 다음 4가지를 빠짐없이 검토하세요:\n"
        "1. 투여경로\n"
        "2. 재구성(용해) 시 어떤 용매로 얼마만큼의 양을 넣어야 하는지, 재구성 후 희석해야 하는지\n"
        "3. 필터(filter)를 사용해서 투여하는지\n"
        "4. 차광해야 하는지"
    )

    user_prompt = f"대상 URL: {url}\n\n추출 대상 텍스트:\n{text}"

    response = client.responses.parse(
        model=model,
        input=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        text_format=DrugPreparationInfo,
    )

    result = response.output_parsed
    if result is None:
        raise RuntimeError("구조화된 추출 결과를 생성하지 못했습니다.")
    result.source_url = url
    return result


def save_outputs(results: list[DrugPreparationInfo], output_dir: Path) -> None:
    """JSON 및 CSV 형태로 결과를 저장합니다."""
    output_dir.mkdir(parents=True, exist_ok=True)

    json_path = output_dir / "extracted_drugs.json"
    with json_path.open("w", encoding="utf-8") as f:
        json.dump([r.model_dump() for r in results], f, ensure_ascii=False, indent=2)

    csv_path = output_dir / "extracted_drugs.csv"
    fieldnames = [
        "source_url",
        "drug_name",
        "administration_routes",
        "administration_route_detail",
        "reconstitution_required",
        "reconstitution_solvent",
        "reconstitution_volume",
        "dilution_required_after_reconstitution",
        "dilution_detail",
        "filter_required",
        "filter_detail",
        "light_protection_required",
        "light_protection_detail",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in results:
            row = r.model_dump()
            row["administration_routes"] = ", ".join(row["administration_routes"])
            row.pop("evidence_quotes", None)
            writer.writerow(row)


def print_summary(info: DrugPreparationInfo) -> None:
    """콘솔에 추출 요약을 출력합니다."""
    print("=" * 60)
    print(f"제품명: {info.drug_name or '미확인'}")
    print(f"URL: {info.source_url}")
    print("-" * 60)
    print(f"[1. 투여경로] {', '.join(info.administration_routes) or '미확인'}")
    print(f"    상세: {info.administration_route_detail}")
    print(
        f"[2. 재구성/희석] 재구성={info.reconstitution_required} | "
        f"용매={info.reconstitution_solvent or '-'} | "
        f"양={info.reconstitution_volume or '-'} | "
        f"재구성 후 희석={info.dilution_required_after_reconstitution}"
    )
    print(f"    희석 상세: {info.dilution_detail}")
    print(f"[3. 필터 사용] {info.filter_required}")
    print(f"    상세: {info.filter_detail}")
    print(f"[4. 차광 여부] {info.light_protection_required}")
    print(f"    상세: {info.light_protection_detail}")
    if info.evidence_quotes:
        print("-" * 60)
        print("[근거 발췌]")
        for q in info.evidence_quotes:
            print(f"  - {q}")
    print("=" * 60)


def main() -> None:
    parser = argparse.ArgumentParser(description="특정 URL에서 의약품 투여·조제 정보를 추출합니다.")
    parser.add_argument("urls", nargs="*", help="분석할 웹페이지 URL 목록 (공백으로 구분)")
    parser.add_argument("--file", type=Path, help="URL이 한 줄에 하나씩 적힌 텍스트 파일 경로")
    parser.add_argument("--model", default="gpt-4o-mini", help="사용할 모델명 (기본값: gpt-4o-mini)")
    parser.add_argument("--out", type=Path, default=Path("output"), help="결과 저장 폴더 (기본값: output)")
    args = parser.parse_args()

    target_urls: list[str] = list(args.urls)
    if args.file:
        file_urls = [
            line.strip()
            for line in args.file.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        target_urls.extend(file_urls)

    if not target_urls:
        parser.error("최소 1개 이상의 URL 또는 --file 옵션을 지정해야 합니다.")

    results: list[DrugPreparationInfo] = []
    for url in target_urls:
        info = extract_drug_info(url=url, model=args.model)
        print_summary(info)
        results.append(info)

    save_outputs(results, args.out)
    print(f"\n저장 완료: {args.out / 'extracted_drugs.json'}, {args.out / 'extracted_drugs.csv'}")


if __name__ == "__main__":
    main()
