import argparse
import json
import statistics
import sys

EOT = 128009
STOPS = (128001, 128008, EOT)
N_CTX = 16384


class bad_trace(ValueError):
   pass


def read(path):
   with open(path) as f:
      return [json.loads(line) for line in f if line.strip()]


def lcp(seqs):
   n = min(map(len, seqs))
   i = next((i for i in range(n) if len({s[i] for s in seqs}) > 1), n)
   return seqs[0][:i]


def gen(r, where):
   if r["why"] == "length" and r["reply"]:
      return r["reply"]
   if r["why"] == "stop" and r["reply"] and r["reply"][-1] in STOPS:
      return r["reply"][:-1]
   raise bad_trace(f"{where}: a {r['why']!r} reply can't end in {r['reply'][-1:]}")


def split(prev, prompt, where):
   if prompt[:len(prev)] != prev:
      raise bad_trace(f"{where}: the prompt doesn't start with the previous prompt")
   if EOT not in prompt[len(prev):]:
      raise bad_trace(f"{where}: no end-of-turn token after the previous prompt")
   e = prompt.index(EOT, len(prev))
   return prompt[len(prev):e], prompt[e:]


def ms(secs, where):
   if secs < 0:
      raise bad_trace(f"{where}: sent before the previous reply ended")
   return round(secs * 1000)


def agent_turns(rs, sys_, info):
   ts = []
   msg = []
   wait = 0
   n_held = 0
   for k, r in enumerate(rs):
      where = f"agent {r['agent']} task {r['task']} step {r['step']}"
      if k == 0:
         msg += r["prompt"][len(sys_):]
         wait += ms(r["send"], where)
      else:
         retok, new = split(rs[k - 1]["prompt"], r["prompt"], where)
         if retok != last:
            info["retok"] += 1
            info["retok_extra"] += len(last) - len(retok)
         msg += new
         wait += ms(r["send"] - rs[k - 1]["end"], where)
      last = gen(r, where)
      if not last:
         n_held += 1
         continue
      ts.append((wait, len(last), msg))
      info["merged"] += n_held
      msg = []
      wait = 0
      n_held = 0
   info["dropped"] += n_held
   return ts


def ctx(sys_, ts):
   n = len(sys_)
   big = 0
   for _, n_gen, msg in ts:
      n += len(msg) + n_gen
      big = max(big, n - 1)
   return big


def pct(xs):
   return {"p50": statistics.median(xs), "max": max(xs)} if xs else {}


def convert(recs, n_ctx=N_CTX):
   info = {"requests": 0, "errors": 0, "merged": 0, "dropped": 0, "retok": 0,
           "retok_extra": 0}
   by = {}
   for r in recs:
      if "err" in r:
         info["errors"] += 1
         continue
      info["requests"] += 1
      by.setdefault(r["agent"], []).append(r)
   if not by:
      raise bad_trace("the trace has no requests")
   runs = [sorted(by[a], key=lambda r: (r["task"], r["step"])) for a in sorted(by)]
   sys_ = lcp([rs[0]["prompt"] for rs in runs])
   if not sys_:
      raise bad_trace("the agents' first prompts share no prefix")
   turns = [agent_turns(rs, sys_, info) for rs in runs]
   turns = [ts for ts in turns if ts]
   if not turns:
      raise bad_trace("no request generated a token")
   big = [ctx(sys_, ts) for ts in turns]
   if sum(big) > n_ctx:
      raise bad_trace(f"the agents' largest contexts {big} add up to more than {n_ctx}")
   prompts = []
   for ts in turns:
      n = len(sys_)
      for _, n_gen, msg in ts:
         prompts.append(n + len(msg))
         n += len(msg) + n_gen
   flat = [t for ts in turns for t in ts]
   info.update(agents=len(turns), turns=len(flat), sys=len(sys_), ctx=big, ctx_sum=sum(big),
               n_ctx=n_ctx, prompt=pct(prompts), gen=pct([t[1] for t in flat]),
               msg=pct([len(t[2]) for t in flat]), wait_ms=pct([t[0] for t in flat]))
   return sys_, turns, info


def write(sys_, turns, out):
   print("sys", *sys_, file=out)
   for i, ts in enumerate(turns):
      for wait, n_gen, msg in ts:
         print("agent", i, wait, n_gen, *msg, file=out)


def main(argv=None):
   p = argparse.ArgumentParser()
   p.add_argument("trace")
   p.add_argument("--out", required=True)
   p.add_argument("--n-ctx", type=int, default=N_CTX)
   a = p.parse_args(argv)
   try:
      sys_, turns, info = convert(read(a.trace), a.n_ctx)
   except bad_trace as e:
      print(f"rejected: {e}", file=sys.stderr)
      return 1
   with open(a.out, "x") as out:
      write(sys_, turns, out)
   for k, v in info.items():
      print(f"# {k}={json.dumps(v)}")
   return 0


if __name__ == "__main__":
   sys.exit(main())
