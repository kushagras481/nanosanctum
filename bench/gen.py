import argparse
import random

BOS = 128000
TOK_MIN = 1000
TOK_MAX = 100000


def main():
   p = argparse.ArgumentParser()
   p.add_argument("--agents", type=int, default=4)
   p.add_argument("--turns", type=int, default=8)
   p.add_argument("--sys", type=int, default=1024)
   p.add_argument("--user", type=int, default=128)
   p.add_argument("--gen", type=int, default=64)
   p.add_argument("--vary", type=float, default=0)
   p.add_argument("--think", type=int, default=0)
   p.add_argument("--seed", type=int, default=1)
   args = p.parse_args()
   if min(args.agents, args.turns, args.sys, args.user, args.gen) < 1:
      p.error("sizes must be positive")
   if not 0 <= args.vary < 1 or args.think < 0:
      p.error("need 0 <= vary < 1 and think >= 0")

   rng = random.Random(args.seed)
   pace = random.Random(f"pace {args.seed}")

   def size(n):
      d = int(n * args.vary)
      return pace.randint(n - d, n + d)

   def toks(n):
      return " ".join(str(rng.randrange(TOK_MIN, TOK_MAX)) for _ in range(n))

   print("sys", BOS, toks(args.sys - 1))
   for turn in range(args.turns):
      for agent in range(args.agents):
         wait = pace.randint(0, args.think) if turn else 0
         print("agent", agent, wait, size(args.gen), toks(size(args.user)))


if __name__ == "__main__":
   main()
