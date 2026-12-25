# Decision models

[Overview](../README.md) · [Results](results.md) · [Reproduction guide](reproduction.md)

## A change in evidence

For the same request, let the reference actions before and after a change be $a_0,a_1$. A pair succeeds only if both predictions match. On pairs with $a_0 \ne a_1$, merely changing the decision earns no credit. On the remaining pairs, the unnecessary switch rate counts changes even when both predictions are wrong. The code reports an empty denominator as `None`.

In the three-action study, $r$ denotes readiness, $u$ the probability that execution remains possible, $p$ the probability of a positive reply and $c$ the price of a query. The decision minimizes these losses, with ties resolved from left to right.

$$
L_X=4(1-r), \qquad L_W=r+p(u-r), \qquad L_Q=c.
$$

Comparing execution with each alternative and using $0 \le p \le 1$ gives

$$
r \ge \max\left(1-\frac{c}{4}, \frac{4-pu}{5-p}\right).
$$

For a conjunction of three confirmations and one permission with nonnegative scores bounded by $q_{\max}$ and $a_{\max}$, readiness cannot exceed $a_{\max}q_{\max}^3$. In one fitted E11 model the bound was 0.689799. The minimum execution loss was approximately 1.241, above even the highest query price of 0.96. The model could never execute in that setting. Replacing just the confirmation branch with a working branch changed 0 to 129 executions. The reverse swap changed 129 to 0. Replacing only the permission branch did not restore execution.

## Which fact to check

A rule over $n$ binary facts is a bit-packed truth table. Bit $i$ of a world stores fact $i$. Bit $w$ of the table stores the decision in world $w$. A mask $K$ identifies observed facts. A certificate is an inclusion-minimal subset of those facts sufficient to determine the decision under every completion. A constant rule has the empty certificate.

The fixed planner examines all permutations of unknown facts and permits early stopping. With independent, equiprobable binary outcomes and unit check cost, the adaptive planner uses

$$
V(s)=1+\min_{i\,\mathrm{unknown}} \tfrac{1}{2}
        \left[V(s_{i=0})+V(s_{i=1})\right].
$$

The terminal value is zero if all completions agree. The remaining unknown count decreases at every step, so induction gives the minimum expected check count. This calculation is exact for small finite rules. It does not establish global optimality under changing costs and stale evidence. The simulated total costs in the experiment records include additional events and charges.

The separate purchase model accepts unequal probabilities and fees. It compares the cost of another fact with the loss of holding, subject to a certificate for execution. See [purchase.py](../evidencefork/purchase.py).

## From scores to actions

### Answer triggering

The WikiQA head uses frozen scores, top and pooled representations, score gaps and lexical overlap. Let $u$ be the probability that an answer exists, and $v$ the conditional probability that the top sentence is correct. The three probabilities are $uv$, $u(1-v)$ and $1-u$. Training can also predict agreement and support from a second scorer. That scorer is absent at inference. The action threshold must be chosen on training data.

### Dialogue

The four labels are Yes, No, More and Irrelevant. With relevance $p$, sufficiency $q$ given relevance, and positive verdict $y$ given sufficiency, the probabilities are

$$
(pqy,\;pq(1-y),\;p(1-q),\;1-p).
$$

The inverse on the interior follows by summing the first three masses, then taking the ratio of the first two to the first three, then the ratio of the first to the first two. This factorization changes how supervision reaches the branches while preserving the interior of the four-class simplex. The code includes masked losses, the alternative tree order and a direct four-class control.

### Passage review

The model receives a current action, a list of possible alternatives and pairwise evidence features. In the passage task the first action is abstention. For a proposed source $j$, support is discounted according to its total similarity to other valid sources. The two attention channels carry support and conflict separately.

A change can yield a gain, a loss or a tie. The model estimates their probabilities and the magnitudes of gain and loss. The expected change is $p_+m_+ - p_-m_-$. The switching policy may subtract a cost and a penalty proportional to the predicted standard deviation and $\sqrt{2\log(1+k)}$ for $k$ alternatives. A tie between the best actions keeps the current one.

The E4 experiment used the 7a review head with width 20, nine epochs, batch size 192, AdamW learning rate 0.003 and a pairwise loss coefficient of 0.3. Its 14,551 parameters exclude the frozen encoder and upstream list scorer. The simple threshold comparison measures the entire pipeline change. Against the matched general branch the estimated difference was +0.425 points [−0.416, +1.314].

## Related work and scope

[CheckList](https://aclanthology.org/2020.acl-main.442/) formalized behavioral tests including invariance. [AgentAbstain](https://arxiv.org/abs/2607.10059) studies paired decisions to act or abstain. [Async-RBench](https://arxiv.org/abs/2610.32429) studies changing task state and repeated checks. [Stochastic Boolean function evaluation](https://arxiv.org/abs/2208.03810) studies adaptive test ordering. EvidenceFork brings paired correctness, unnecessary changes, action costs and failure diagnosis into a common experimental program. The studies do not compare numerical scores across those different benchmarks.
