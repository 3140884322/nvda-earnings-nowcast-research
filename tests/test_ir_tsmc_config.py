from datetime import date

from src.config import load_project_config
from src.data_sources.company_ir import InvestorRelationsClient
from src.data_sources.tsmc_monthly_revenue import TsmcMonthlyRevenueClient, url_for_year
from src.snapshot_store import SnapshotStore


class FakeResponse:
    def __init__(self, status_code: int, text: str = "") -> None:
        self.status_code = status_code
        self.text = text
        self.headers = {"content-type": "text/html"}


class FakeSession:
    def __init__(self, response: FakeResponse) -> None:
        self.response = response
        self.headers = {}

    def get(self, _url, timeout):
        return self.response


def test_companies_config_loads():
    config = load_project_config("config/companies.yaml")

    assert config.companies["NVDA"].cik == "0001045810"
    assert config.companies["MSFT"].fiscal_calendar["fiscal_year_end"] == "06-30"


def test_ir_fetch_success_is_not_field_validation_and_failure_is_unavailable(tmp_path):
    success_client = InvestorRelationsClient(
        session=FakeSession(FakeResponse(200, "<html>official page</html>")),
        request_interval_seconds=0,
        max_retries=0,
    )
    success = success_client.fetch_page(
        url="https://example.com/ir",
        ticker="TEST",
        source_name="test ir",
        as_of_date=date(2026, 1, 31),
        snapshot_store=SnapshotStore(tmp_path),
    )

    assert success.record.status == "fetched"
    assert success.record.extra["data_status"] == "fetched"
    assert success.record.metric_name is None

    failure_client = InvestorRelationsClient(
        session=FakeSession(FakeResponse(503)),
        request_interval_seconds=0,
        max_retries=0,
    )
    result = failure_client.fetch_page(
        url="https://example.com/ir",
        ticker="TEST",
        source_name="test ir",
        as_of_date=date(2026, 1, 31),
        snapshot_store=SnapshotStore(tmp_path),
        raise_on_error=False,
    )

    assert result.record.status == "unavailable"
    assert result.record.error_message
    assert result.snapshot_path is not None
    assert result.snapshot_path.exists()


def test_tsmc_url_template():
    assert url_for_year(2026) == "https://investor.tsmc.com/english/monthly-revenue/2026"


def test_tsmc_fetch_success_is_not_field_validation_and_failure_is_unavailable(tmp_path):
    success_client = TsmcMonthlyRevenueClient(
        session=FakeSession(FakeResponse(200, "<html><body>TSMC</body></html>")),
        request_interval_seconds=0,
        max_retries=0,
    )
    success = success_client.fetch_year(
        year=2026,
        as_of_date=date(2026, 1, 31),
        snapshot_store=SnapshotStore(tmp_path),
    )

    assert success.record.status == "fetched"
    assert success.record.extra["data_status"] == "fetched"
    assert success.parsed_rows == []

    failure_client = TsmcMonthlyRevenueClient(
        session=FakeSession(FakeResponse(503)),
        request_interval_seconds=0,
        max_retries=0,
    )
    result = failure_client.fetch_year(
        year=2026,
        as_of_date=date(2026, 1, 31),
        snapshot_store=SnapshotStore(tmp_path),
        raise_on_error=False,
    )

    assert result.record.status == "unavailable"
    assert result.record.error_message
    assert result.parsed_rows == []
