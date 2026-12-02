# ledger

A small expense tracker. Each line of a ledger file is one entry:

    2024-03-02 groceries at corner shop -42.10 #food #home

The date comes first, then a memo, then the amount, with tags (`#name`) anywhere after the
date. Spending is negative and income is positive. Lines starting with `;` are comments.

Budget files hold one `tag = amount` limit per line, for spending per month.

Run the tests with `python -m unittest discover -s tests`.
