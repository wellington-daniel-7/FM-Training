"""Synthetic tables with the same layout, column names and types as the 10k bank dataset.

    python scripts/make_fake_bank10k.py --out data/fake_bank10k --shards 2 --customers 60

Writes <out>/10k_data/<table>/<shard>.parquet for: customer_profile, customer_snapshot,
product_snapshot, product_event, txn_event, interaction_event, session, collections_case,
collections_case_snapshot, fraud_case, fraud_case_snapshot, and merchant/merchants.parquet.
Values are random; only the structure matches. Used by the tests.
"""

import argparse
import sys
from decimal import Decimal
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pragma import storage  # noqa: E402

DEC = pa.decimal128(18, 2)
T0 = np.datetime64("2025-10-01T00:00:00", "us")
T1 = np.datetime64("2028-06-30T00:00:00", "us")


def _ts(rng, n, lo=T0, hi=T1):
    span = (hi - lo).astype("int64")
    return lo + rng.integers(0, span, n).astype("timedelta64[us]")


def _dec(x):
    return [None if v is None or (isinstance(v, float) and np.isnan(v)) else Decimal(f"{v:.2f}") for v in x]


def _pick(rng, opts, n, p_null=0.0):
    out = rng.choice(opts, n).astype(object)
    out[rng.random(n) < p_null] = None
    return out.tolist()


def _write(table, out, name, shard):
    buf = pa.BufferOutputStream()
    pq.write_table(table, buf)
    storage.write_bytes(storage.join(out, "10k_data", name, f"{shard}.parquet"), buf.getvalue().to_pybytes())


def make_shard(rng, shard_idx, n_cust, merchants):
    sid = f"c01{20 + 2 * shard_idx:02d}000"
    custs = [f"CIN00099{20 + 2 * shard_idx:02d}{i:03d}" for i in range(n_cust)]
    risk = rng.beta(2, 5, n_cust)
    open_dates = _ts(rng, n_cust, np.datetime64("2010-01-01T00:00:00", "us"), np.datetime64("2026-03-01T00:00:00", "us"))
    closed = rng.random(n_cust) < 0.1
    close_dates = [np.datetime64(_ts(rng, 1)[0], "D").item() if c else None for c in closed]
    tables = {}
    tables["customer_profile"] = pa.table({
        "customer_id": custs,
        "cust_segment": _pick(rng, ["MASS", "AFFLUENT"], n_cust),
        "relationship_open_date": pa.array(open_dates.astype("datetime64[D]")),
        "acc_cre_ts": pa.array(open_dates),
        "relationship_close_date": pa.array(close_dates, pa.date32()),
        "customer_is_active": pa.array((~closed).tolist()),
        "is_cust_stat_clr_y_n": _pick(rng, ["Y", "N"], n_cust),
        "home_currency": _pick(rng, ["USD", "AUD"], n_cust),
        "nationality_country_code": _pick(rng, ["US", "MX"], n_cust, 0.1),
        "residence_country": _pick(rng, ["US", "AU"], n_cust),
        "residence_state": _pick(rng, ["CA", "TX", "NY", "FL"], n_cust, 0.05),
        "employment_status": _pick(rng, ["SALARIED", "SELF_EMPLOYED", "STUDENT", "RETIRED"], n_cust, 0.1),
        "occupation_category": _pick(rng, ["EDUCATION", "LEGAL", "TECHNOLOGY_IT"], n_cust, 0.2),
        "income_band": _pick(rng, ["USD_0_25K", "USD_25K_50K", "USD_75K_100K"], n_cust, 0.1),
        "kyc_status": _pick(rng, ["COMPLETED", "EXPIRED", "PENDING"], n_cust),
        "kyc_risk_rating": _pick(rng, ["LOW", "MEDIUM"], n_cust, 0.05),
        "kyc_last_review_date": pa.array(_ts(rng, n_cust).astype("datetime64[D]")),
        "preferred_contact_channel": _pick(rng, ["SMS", "EMAIL"], n_cust, 0.05),
        "marketing_consent": pa.array((rng.random(n_cust) < 0.3).tolist()),
    })

    def per_customer(k_mean):
        counts = rng.poisson(k_mean, n_cust)
        idx = np.repeat(np.arange(n_cust), counts)
        return idx, len(idx)

    i, n = per_customer(12)
    tables["customer_snapshot"] = pa.table({
        "customer_id": [custs[j] for j in i],
        "snapshot_date": pa.array(_ts(rng, n).astype("datetime64[D]")),
        "age_band": _pick(rng, ["25-34", "35-44", "45-54"], n),
        **{c: pa.array((rng.random(n) < 0.5).tolist()) for c in
           ["has_checking", "has_debit", "has_credit", "has_wallet", "has_mortgage", "has_consumer_loan"]},
        "y_n_eligible_mortgage": _pick(rng, ["Y", "N"], n),
        "credit_score_bureau": pa.array((800 - 250 * risk[i] + rng.normal(0, 20, n)).astype("int32")),
        "credit_score_internal": pa.array(_dec(0.01 + 0.08 * risk[i]), pa.decimal128(10, 4)),
        "credit_score_bureau_date": pa.array(_ts(rng, n).astype("datetime64[D]")),
        "credit_score_internal_date": pa.array(_ts(rng, n).astype("datetime64[D]")),
        "credit_score_internal_version": _pick(rng, ["PL_ORIG_v4.1", "PL_BEH_v2.3"], n),
        "credit_bureau_source": _pick(rng, ["EXPERIAN", "EQUIFAX", "TRANSUNION"], n),
        "total_aum": pa.array(_dec(rng.lognormal(9, 1.5, n)), DEC),
        "wealth_band": _pick(rng, ["USD_0_50K", "USD_50K_250K"], n, 0.2),
        "risk_profile_code": _pick(rng, ["GROWTH", "CONSERVATIVE"], n, 0.3),
    })

    i, n = per_customer(40)
    prods = [f"PRD016{shard_idx}{j:04d}{rng.integers(0, 3)}" for j in i]
    dd = np.where(rng.random(n) < 0.05 + 0.3 * risk[i], rng.integers(1, 120, n), 0).astype("int32")
    tables["product_snapshot"] = pa.table({
        "product_id": prods, "customer_id": [custs[j] for j in i],
        "snapshot_date": pa.array(_ts(rng, n).astype("datetime64[D]")),
        "product_type": _pick(rng, ["CHECKING_ACCOUNT", "DEBIT_CARD", "CREDIT_CARD"], n),
        "product_tier": _pick(rng, ["GOLD", "SILVER", "STANDARD"], n),
        "card_network": _pick(rng, ["VISA"], n, 0.4),
        "currency": _pick(rng, ["USD"], n),
        "open_date": pa.array(_ts(rng, n, np.datetime64("2010-01-01T00:00:00", "us")).astype("datetime64[D]")),
        "close_date": pa.array([None] * n, pa.date32()),
        "product_status": _pick(rng, ["ACTIVE", "BLOCKED", "CLOSED"], n),
        "account_number_masked": [f"****{rng.integers(1000, 9999)}" for _ in range(n)],
        "linked_product_id": _pick(rng, ["PRD0160000000"], n, 0.7),
        "current_balance": pa.array(_dec(rng.lognormal(7, 1.5, n)), DEC),
        "credit_limit": pa.array(_dec(np.where(rng.random(n) < 0.5, rng.integers(1000, 10000, n), np.nan)), DEC),
        "interest_rate_pct": pa.array(_dec(np.where(rng.random(n) < 0.5, 19.0, np.nan)), pa.decimal128(6, 3)),
        "days_delinquent": pa.array(dd),
        "delinquency_start_date": pa.array([None] * n, pa.date32()),
        "overdue_amount": pa.array(_dec(dd * 3.0), DEC),
        "overdue_principal_amt": pa.array(_dec(dd * 2.0), DEC),
        "instalments_missed_count": pa.array((dd // 30).astype("int32")),
        "principal_amount": pa.array([None] * n, DEC), "sanctioned_amount": pa.array([None] * n, DEC),
        "instalment_amount": pa.array([None] * n, DEC),
        "instalment_frequency": _pick(rng, ["MONTHLY"], n, 0.8),
        "tenor_days": pa.array([None] * n, pa.int32()),
        "premature_withdrawal_flag": pa.array((rng.random(n) < 0.01).tolist()),
        "last_statement_date": pa.array(_ts(rng, n).astype("datetime64[D]")),
        "last_due_date": pa.array(_ts(rng, n).astype("datetime64[D]")),
        "last_payment_status": _pick(rng, ["FULL", "MINIMUM", "MISSED"], n, 0.5),
        "minimum_due": pa.array(_dec(rng.lognormal(3, 1, n)), DEC),
    })

    i, n = per_customer(30)
    tables["product_event"] = pa.table({
        "prd_event_id": [f"PEV{k:09d}" for k in range(n)], "product_id": [f"PRD{k}" for k in range(n)],
        "customer_id": [custs[j] for j in i],
        "event_date": pa.array(_ts(rng, n).astype("datetime64[D]")),
        "event_type": _pick(rng, ["STATUS_CHANGE", "STATEMENT_ISSUED", "CLOSURE", "LIMIT_CHANGE"], n),
        "initiated_by": _pick(rng, ["SYSTEM", "CUSTOMER"], n),
        "old_limit": pa.array(_dec(np.where(rng.random(n) < 0.1, 5000.0, np.nan)), DEC),
        "new_limit": pa.array(_dec(np.where(rng.random(n) < 0.1, 7000.0, np.nan)), DEC),
        "dpd_reset_flag": _pick(rng, ["Y", "N"], n, 0.9), "application_id": _pick(rng, ["APP1"], n, 0.9),
        "product_code": _pick(rng, ["PL", "CC"], n, 0.9), "stage_name": _pick(rng, ["DECISION"], n, 0.9),
        "application_channel": _pick(rng, ["APP", "WEB"], n, 0.9),
        "final_outcome": _pick(rng, ["APPROVED", "DECLINED"], n, 0.9),
        "approved_amount": pa.array(_dec(np.where(rng.random(n) < 0.05, 3000.0, np.nan)), DEC),
    })

    i, n = per_customer(400)
    ev_ts = _ts(rng, n)
    tables["txn_event"] = pa.table({
        "txn_event_id": [f"TXN{k:012d}" for k in range(n)],
        "record_type": _pick(rng, ["AUTHORIZATION", "POSTING", "TERMINAL_EVENT"], n),
        "link_reference": [f"{k:013d}" for k in range(n)], "linked_event_id": _pick(rng, ["TXN1"], n, 0.6),
        "customer_id": [custs[j] for j in i], "product_id": [f"PRD{j}" for j in i],
        "merchant_id": _pick(rng, merchants, n, 0.1),
        "event_timestamp": pa.array(ev_ts),
        "posted_timestamp": pa.array(np.where(rng.random(n) < 0.5, ev_ts + np.timedelta64(86_400_000_000, "us"),
                                              np.datetime64("NaT", "us"))),
        "settlement_timestamp": pa.array(np.where(rng.random(n) < 0.5, ev_ts + np.timedelta64(172_800_000_000, "us"),
                                                  np.datetime64("NaT", "us"))),
        "record_available_timestamp": pa.array(ev_ts + rng.integers(1, 3 * 86_400_000_000, n).astype("timedelta64[us]")),
        "amount": pa.array(_dec(rng.lognormal(3.5 + risk[i], 1, n)), DEC), "currency": _pick(rng, ["USD"], n),
        "fx_rate": pa.array(_dec(np.ones(n)), pa.decimal128(12, 6)),
        "balance_before": pa.array(_dec(np.where(rng.random(n) < 0.5, rng.lognormal(7, 1, n), np.nan)), DEC),
        "decision": _pick(rng, ["APPROVED", "DECLINED"], n, 0.4), "posting_status": _pick(rng, ["POSTED"], n, 0.5),
        "decline_category": _pick(rng, ["EXPIRED_CARD", "NSF"], n, 0.95),
        "is_customer_caused": pa.array([None if rng.random() < 0.9 else True for _ in range(n)], pa.bool_()),
        "txn_channel": _pick(rng, ["POS", "ECOMMERCE", "ATM"], n), "initiator_type": _pick(rng, ["CUSTOMER"], n, 0.5),
        "pos_entry_mode": _pick(rng, ["CHIP", "CONTACTLESS", "TOKEN"], n, 0.4),
        "transaction_type": _pick(rng, ["PURCHASE", "WITHDRAWAL", "TRANSFER"], n),
        "category": _pick(rng, ["DINING", "SHOPPING", "CASH", "TRANSPORT"], n),
        "merchant_country": _pick(rng, ["US"], n, 0.1), "customer_country_code": _pick(rng, ["US"], n),
        "is_recurring": pa.array((rng.random(n) < 0.1).tolist()),
        "reversed_transaction_id": _pick(rng, ["TXN2"], n, 0.99),
        "debit_credit_indicator": _pick(rng, ["D", "C"], n),
        "counterparty_type": _pick(rng, ["MERCHANT", "OWN_ACCOUNT"], n),
        "account_number_masked": [f"****{rng.integers(1000, 9999)}" for _ in range(n)],
        "payment_funding_product": _pick(rng, ["CARD"], n, 0.9), "cvv_result": _pick(rng, ["MATCH"], n, 0.8),
        "pin_verified_flag": pa.array([None if rng.random() < 0.5 else True for _ in range(n)], pa.bool_()),
        "threeds_flag": pa.array([None if rng.random() < 0.8 else False for _ in range(n)], pa.bool_()),
        "threeds_outcome": _pick(rng, ["AUTHENTICATED"], n, 0.9),
        "is_fraud_flagged": pa.array((rng.random(n) < 0.01).tolist()), "alert_id": _pick(rng, ["FRDA1"], n, 0.99),
    })

    i, n = per_customer(500)
    tables["interaction_event"] = pa.table({
        "event_id": [f"EVT{k:014d}" for k in range(n)], "session_id": [f"SES{k // 20:012d}" for k in range(n)],
        "customer_id": [custs[j] for j in i], "event_time": pa.array(_ts(rng, n)),
        "event_sequence_number": pa.array(rng.integers(1, 30, n).astype("int32")),
        "event_type": _pick(rng, ["LOGIN_ATTEMPT", "LOGIN_SUCCESS", "PAGE_VIEW", "ERROR"], n),
        "page_or_screen": _pick(rng, ["HOME", "CARDS", "LOANS", "HELP"], n),
        "journey_name": _pick(rng, ["BROWSE", "PAYMENT", "APPLY_LOAN"], n),
        "journey_completed_flag": pa.array([None if rng.random() < 0.8 else True for _ in range(n)], pa.bool_()),
        "product_in_context": _pick(rng, ["CREDIT_CARD"], n, 0.8), "error_code": _pick(rng, ["E42"], n, 0.95),
        "transaction_id": _pick(rng, ["TXN3"], n, 0.95),
        "amt_txn": pa.array(_dec(np.where(rng.random(n) < 0.05, 100.0, np.nan)), DEC),
    })

    i, n = per_customer(40)
    s_ts = _ts(rng, n)
    tables["session"] = pa.table({
        "session_id": [f"SES{k:012d}" for k in range(n)], "customer_id": [custs[j] for j in i],
        "session_start": pa.array(s_ts),
        "session_end": pa.array(s_ts + rng.integers(60, 1800, n).astype("timedelta64[s]").astype("timedelta64[us]")),
        "session_channel": _pick(rng, ["MOBILE_APP", "WEB"], n), "device_type": _pick(rng, ["PHONE", "DESKTOP"], n),
        "os": _pick(rng, ["IOS", "ANDROID", "WINDOWS"], n), "browser": _pick(rng, ["CHROME"], n, 0.6),
        "app_version": _pick(rng, ["7.1.4", "7.2.0"], n, 0.3), "login_method": _pick(rng, ["BIOMETRIC", "PIN"], n),
        "login_status": _pick(rng, ["SUCCESS", "FAILURE"], n), "login_failure_reason": _pick(rng, ["BAD_PIN"], n, 0.95),
        "device_id": [f"{rng.integers(0, 2**63):x}" for _ in range(n)],
        "is_trusted_flag": pa.array((rng.random(n) < 0.3).tolist()),
        "ip_address_hash": [f"{rng.integers(0, 2**63):x}" for _ in range(n)],
        "geo_location_hash": [f"{rng.integers(0, 2**40):x}" for _ in range(n)],
    })

    # collections: more likely for risky customers
    has_case = rng.random(n_cust) < 0.15 + 0.6 * risk
    ci = np.flatnonzero(has_case)
    n = len(ci)
    case_ids = [f"COL07{shard_idx}{k:07d}" for k in range(n)]
    c_ts = _ts(rng, n, np.datetime64("2026-01-01T00:00:00", "us"))
    tables["collections_case"] = pa.table({
        "collection_case_id": case_ids, "product_id": [f"PRD{k}" for k in range(n)],
        "customer_id": [custs[j] for j in ci], "case_open_timestamp": pa.array(c_ts),
        "case_open_dpd": pa.array(rng.integers(31, 40, n).astype("int32")),
        "outstanding_at_assignment": pa.array(_dec(rng.lognormal(7, 1, n)), DEC),
        "strategy_segment_code": _pick(rng, ["STANDARD_TREATMENT", "HIGH_BALANCE_PRIORITY"], n),
        "promise_made_timestamp": pa.array(c_ts + np.timedelta64(86_400_000_000 * 3, "us")),
        "promise_amount": pa.array(_dec(rng.lognormal(6, 1, n)), DEC),
        "promise_date": pa.array((c_ts + np.timedelta64(86_400_000_000 * 10, "us")).astype("datetime64[D]")),
        "arrangement_type": _pick(rng, ["SHORT_TERM_DEFERRAL"], n, 0.5),
        "arrangement_start_date": pa.array((c_ts + np.timedelta64(86_400_000_000 * 5, "us")).astype("datetime64[D]")),
        "number_of_instalments": pa.array(rng.integers(3, 12, n).astype("int32")),
        "instalment_amount": pa.array(_dec(rng.lognormal(5, 1, n)), DEC),
        "total_arrangement_amount": pa.array(_dec(rng.lognormal(7, 1, n)), DEC),
    })
    rows = np.repeat(np.arange(n), 4)
    tables["collections_case_snapshot"] = pa.table({
        "snapshot_date": pa.array((c_ts[rows] + (np.tile(np.arange(4), n) * 7 * 86_400_000_000).astype("timedelta64[us]")).astype("datetime64[D]")),
        "collection_case_id": [case_ids[k] for k in rows],
        "collection_stage": _pick(rng, ["SOFT", "AGENCY", "LEGAL"], len(rows)),
        "case_status": _pick(rng, ["OPEN", "CLOSED"], len(rows)),
        "case_close_reason": _pick(rng, ["CURED"], len(rows), 0.8),
        "amount_collected_to_date": pa.array(_dec(rng.lognormal(5, 1, len(rows))), DEC),
        "promise_status": _pick(rng, ["KEPT"], len(rows), 0.7), "arrangement_status": _pick(rng, ["ACTIVE"], len(rows), 0.7),
        "dpd_at_action": pa.array(rng.integers(0, 120, len(rows)).astype("int32")),
        "action_id": _pick(rng, ["COLA1"], len(rows), 0.3),
        "action_timestamp": pa.array(c_ts[rows] + np.timedelta64(3_600_000_000, "us")),
        "action_channel": _pick(rng, ["LETTER", "OUTBOUND_CALL"], len(rows), 0.3),
        "contact_outcome": _pick(rng, ["NO_CONTACT", "PROMISE_OBTAINED"], len(rows), 0.3),
        "collections_action_type": _pick(rng, ["REMINDER", "NEGOTIATION"], len(rows), 0.3),
        "collections_outcome": _pick(rng, ["UNRESOLVED", "PAYMENT"], len(rows), 0.3),
        "action_amount_collected": pa.array([None] * len(rows), DEC), "writeoff_amount": pa.array([None] * len(rows), DEC),
        "recovery_amount": pa.array([None] * len(rows), DEC), "recovery_source": _pick(rng, ["AGENCY"], len(rows), 0.95),
    })

    has_alert = rng.random(n_cust) < 0.3
    fi = np.flatnonzero(has_alert)
    n = len(fi)
    alert_ids = [f"FRDA01{shard_idx}{k:09d}" for k in range(n)]
    a_ts = _ts(rng, n)
    is_case = rng.random(n) < 0.4
    tables["fraud_case"] = pa.table({
        "alert_id": alert_ids, "customer_id": [custs[j] for j in fi], "alert_timestamp": pa.array(a_ts),
        "alert_type": _pick(rng, ["SCAM", "CARD_FRAUD", "ACCOUNT_TAKEOVER"], n),
        "detection_source": _pick(rng, ["RULE_ENGINE", "ML_MODEL"], n),
        "alert_score_model_version": _pick(rng, ["FRD-SCORE-v4.1"], n),
        "fraud_case_id": [f"FRDC{k:010d}" if c else None for k, c in enumerate(is_case)],
        "case_open_timestamp": pa.array(np.where(is_case, a_ts + np.timedelta64(86_400_000_000, "us"), np.datetime64("NaT", "us"))),
        "fraud_type": [rng.choice(["CARD_FRAUD", "SCAM"]) if c else None for c in is_case],
    })
    rows = np.repeat(np.arange(n), 2)
    tables["fraud_case_snapshot"] = pa.table({
        "snapshot_date": pa.array((a_ts[rows] + (np.tile(np.arange(2), n) * 7 * 86_400_000_000).astype("timedelta64[us]")).astype("datetime64[D]")),
        "alert_id": [alert_ids[k] for k in rows],
        "alert_status": _pick(rng, ["PENDING_REVIEW", "ESCALATED_TO_CASE", "CLOSED_FALSE_POSITIVE"], len(rows)),
        "case_status": _pick(rng, ["UNDER_INVESTIGATION"], len(rows), 0.6),
        "victim_or_perpetrator": _pick(rng, ["CUSTOMER_IS_VICTIM"], len(rows), 0.7),
        "case_disposition": _pick(rng, ["CONFIRMED_FRAUD"], len(rows), 0.8),
        "disposition_timestamp": pa.array([None] * len(rows), pa.timestamp("us")),
        "total_exposure_amount": pa.array(_dec(rng.lognormal(7, 1, len(rows))), DEC),
        "confirmed_loss_amount": pa.array([None] * len(rows), DEC),
    })
    return sid, tables


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--shards", type=int, default=2)
    ap.add_argument("--customers", type=int, default=60, help="per shard")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    rng = np.random.default_rng(a.seed)
    merchants = [f"MER1{k:07d}" for k in range(200)]
    m = pa.table({"merchant_id": merchants, "primary_mcc": _pick(rng, ["5411", "5812", "7995", "5999"], 200),
                  "merchant_country": _pick(rng, ["US"], 200)})
    buf = pa.BufferOutputStream(); pq.write_table(m, buf)
    storage.write_bytes(storage.join(a.out, "10k_data", "merchant", "merchants.parquet"), buf.getvalue().to_pybytes())
    for s in range(a.shards):
        sid, tables = make_shard(rng, s, a.customers, merchants)
        for name, t in tables.items():
            _write(t, a.out, name, sid)
    print(f"wrote {a.shards} shards x {a.customers} customers to {storage.join(a.out, '10k_data')}")


if __name__ == "__main__":
    main()
