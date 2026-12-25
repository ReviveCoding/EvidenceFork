"""An exact three-fact calculation and a paired decision example."""
from evidencefork.decisions import Estimate, ClauseState, evaluate_pairs
from evidencefork.planning import dynamic, fixed, observe, truth_table, verdict


def main():
    # The active approval depends on the account type.
    rule = truth_table(3, lambda company, business, personal: business if company else personal)
    print("Mean checks, optimized fixed order:", fixed(rule, 0, 0, 3)[0])
    print("Mean checks, adaptive order:", dynamic(rule, 0, 0, 3)[0])
    for world in range(8):
        known, values, order = observe(rule, 0, 0, 3, "R4S", world)
        print(f"facts={world:03b} order={order} decision={verdict(rule, known, values, 3)}")

    state = ClauseState([("pass", "paid"), ("pass", "comp")],
                        {"pass": True, "paid": True, "comp": None})
    checks = state.update({"paid": False})
    print("Rechecked", checks, "clause. Current states:", state.states)

    # Revoke approval in one pair and vary an irrelevant field in the other.
    before = Estimate(.97, .99, .5, .5).action()
    revoked = Estimate(0, 0, .5, .5).action()
    print(evaluate_pairs([("execute", "hold"), ("execute", "execute")],
                         [(before, revoked), (before, before)]))


if __name__ == "__main__":
    main()
