from __future__ import annotations

import argparse
import os
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from mstrbtc.providers import BinanceProvider, CSVProvider, SECProvider, YahooProvider
from mstrbtc.sample_data import write_sample_bundle
from mstrbtc.storage import ResearchStore


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def generate_sample() -> None:
    paths = write_sample_bundle(project_root())
    print("\n".join(str(p) for p in paths))


def sec_user_agent_from_environment() -> str:
    user_agent = os.environ.get("SEC_USER_AGENT", "").strip()
    if "@" not in user_agent:
        raise RuntimeError(
            "SEC_USER_AGENT must identify the application and a contact email; "
            "see .env.example"
        )
    return user_agent


def ingest_public(start: str, end: str | None) -> None:
    root = project_root()
    store = ResearchStore(root)
    start_dt = datetime.fromisoformat(start).replace(tzinfo=UTC)
    end_dt = datetime.fromisoformat(end).replace(tzinfo=UTC) if end else datetime.now(UTC)
    yahoo = YahooProvider().fetch(["MSTR", "QQQ", "BTC-USD"], start_dt, end_dt, "1d")
    store.write_frame(
        "public_daily_yahoo",
        yahoo,
        {
            "source": "yfinance_convenience",
            "data_cutoff": end_dt.isoformat(),
            "schema_version": "market_v1",
        },
    )

    binance = BinanceProvider()
    chunks = []
    cursor = start_dt
    while cursor < end_dt:
        chunk_end = min(cursor + pd.Timedelta(days=1490), end_dt)
        chunk = binance.klines("BTCUSDT", "1d", cursor, chunk_end)
        if not chunk.empty:
            chunks.append(chunk)
            cursor = chunk["open_time"].max().to_pydatetime() + pd.Timedelta(days=1)
        else:
            break
    if chunks:
        store.write_frame(
            "public_daily_binance",
            pd.concat(chunks).drop_duplicates("open_time").set_index("open_time"),
            {
                "source": "binance_public",
                "data_cutoff": end_dt.isoformat(),
                "schema_version": "market_v1",
            },
        )
    sec = SECProvider(sec_user_agent_from_environment())
    facts = sec.company_facts()
    fact_rows = []
    for taxonomy, concepts in facts.get("facts", {}).items():
        for concept, payload in concepts.items():
            fact_rows.append(
                {
                    "taxonomy": taxonomy,
                    "concept": concept,
                    "label": payload.get("label"),
                    "description": payload.get("description"),
                }
            )
    store.write_frame(
        "sec_company_fact_catalog",
        pd.DataFrame(fact_rows),
        {
            "source": "sec_edgar",
            "data_cutoff": end_dt.isoformat(),
            "schema_version": "sec_catalog_v1",
        },
    )


def ingest_file(name: str, path: str) -> None:
    frame = CSVProvider(path).read()
    ResearchStore(project_root()).write_frame(
        name,
        frame,
        {
            "source": "user_supplied_file",
            "data_cutoff": datetime.now(UTC).isoformat(),
            "schema_version": "user_supplied_v1",
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="MSTR-BTC Dependence Atlas utilities")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("generate-sample")
    ingest = sub.add_parser("ingest-public")
    ingest.add_argument("--start", default="2020-08-11")
    ingest.add_argument("--end")
    file_ingest = sub.add_parser("ingest-file")
    file_ingest.add_argument("--name", required=True)
    file_ingest.add_argument("--path", required=True)
    args = parser.parse_args()
    if args.command == "generate-sample":
        generate_sample()
    elif args.command == "ingest-public":
        ingest_public(args.start, args.end)
    elif args.command == "ingest-file":
        ingest_file(args.name, args.path)


if __name__ == "__main__":
    main()
