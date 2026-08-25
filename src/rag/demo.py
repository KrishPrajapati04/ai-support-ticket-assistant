import json

from src.rag.assistant import generate_support_assistance


DEMO_TICKET = (
    "My card was charged twice for the same subscription "
    "period and I need help fixing it."
)


class DemoFakeLLM:
    """Deterministic demo client that never calls an external provider."""

    provider = "simulated"
    requested_model = "deterministic-demo"

    def __init__(self) -> None:
        self.received_messages = None

    def generate(self, messages):
        self.received_messages = messages

        return {
            "text": (
                "Please review the billing history and compare the "
                "amount, date, and billing period of both transactions. "
                "Check whether either charge is still pending and confirm "
                "that separate workspaces are not being billed. If the "
                "duplicate remains, collect the invoice numbers, dates, "
                "amounts, and account details for the billing team."
            ),
            "provider": self.provider,
            "requested_model": self.requested_model,
            "actual_model": self.requested_model,
        }


def main() -> None:
    fake_llm = DemoFakeLLM()

    result = generate_support_assistance(
        DEMO_TICKET,
        top_k=3,
        llm_client=fake_llm,
    )

    print("Generation: SIMULATED (no OpenRouter request)")
    print("Grounded prompt constructed:", bool(
        fake_llm.received_messages
    ))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
