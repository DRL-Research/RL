"""
Baselines re-run under the MAPS resubmission protocol (same env, scenario pool,
episode budget, team reward, seeds and eval_job metrics as MAPS).

  idm          rule-based (eval only), src/baseline/idm.py
  central_ppo  one PPO policy on the 25-D global state, 3 factorised Bernoulli heads
  mappo        shared actor on local 4-D state, centralised critic on global state + id
  ippo         shared actor + critic on local 4-D state
  uncompressed MAPS Worker with own state + full 25-D global state instead of z (IPPO)
  qmix / vdn   shared agent Q-net on local state, monotonic / additive mixer
  qmix_full / vdn_full  same with agent input own state ++ 25-D global state
  maps_q       Master M(s) -> z broadcast to the shared Q-net [o_i, z], trained by the TD loss
  central_q    one attention network over all vehicles -> Q-values of every vehicle (no worker), same learner
  copa         COPA (Liu et al. 2021): coach strategy z every T steps, variational objective, src/baseline/copa.py
  commnet / tarmac  learned peer-to-peer communication (value decomposition, VDN mixer),
               message dim = --msg-dim (default 4 = the MAPS z size), src/baseline/comm.py
  hammer       central agent (global state + previous actions) sends each car a learned message, PPO,
               message dim = --msg-dim, src/baseline/hammer.py

See docs/obs_spec.md for the observation / reward / parameter-count table.
"""

PPO_METHODS = ("central_ppo", "mappo", "ippo", "uncompressed", "hammer")
VALUE_METHODS = ("qmix", "vdn", "qmix_full", "vdn_full", "maps_q", "central_q", "copa", "commnet", "tarmac")
CLASSIC_METHODS = ("coma", "vn_maddpg", "ma_ga_ddpg", "social_attention")   # src/baseline/classic.py
LEARNED_METHODS = PPO_METHODS + VALUE_METHODS + CLASSIC_METHODS
METHODS = ("idm",) + LEARNED_METHODS
