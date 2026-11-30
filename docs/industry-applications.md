# Where the model applies in industry

Survey made on 2026-11-30 for the term project. It answers two questions: which real systems look like the model we simulate, and which real conditions the model leaves out. The second list is what the experiments E11–E14 add (see [experiment-log.md](experiment-log.md)).

**The model** (Zhang & Si, 2020): a machine of K components in series; each component's degradation is its own process plus a process shared by all components; the machine is inspected every τ time units; at an inspection any subset of components can be replaced; a failed machine is found only at the next inspection and costs c_D per unit of downtime.

**How far each source was checked**

- **[P]** the paper itself (publisher page, arXiv page or PDF) was read
- **[A]** only the abstract or the bibliographic record in an index or repository was read
- **[S]** only another paper's description of it was read

Statements marked *(inference)* are our own mapping, not something a source says.

## Sectors

| Sector | What maps to the model | What does not fit | Sources |
|---|---|---|---|
| Offshore wind | Main bearing, gearbox and generator of one turbine as components. Sending a team to the farm is a cost shared by everything maintained on that visit (set-up cost). Limited crews and forecast production appear in later RL work. Wind loading as shared degradation *(inference)* | Many turbines, weather windows, travel times | Tian et al. 2011 [A]; Pinciroli et al. 2021 [S]; Borsotti et al. 2026 [P] |
| Semiconductor manufacturing | A real serial, buffered production line whose last machine deteriorates; fixed maintenance intervals are the current practice. In a cluster tool, PM tasks on different chambers must be coordinated to keep the tool available | Product quality rather than failure is what deteriorates; buffers and WIP matter; chambers of a cluster tool are not a pure series system *(inference)* | Leenen et al. 2024 [P]; Yao et al. 2004 [P]; Valet et al. 2022 [A] |
| Production lines and machine tools | The paper's own examples: machine tools, and a gearbox whose gears all receive a shock when the engine starts or stops. A DDQN policy on a serial line was reported to perform group and opportunistic maintenance without being told to | Lines have buffers and several machines; the paper itself uses no real data | Zhang & Si 2020 [P]; Huang et al. 2020 [A]; Kuhnle et al. 2019 [S] |
| Medical imaging equipment | Filaments of interventional X-ray systems: independent degradation, a shared set-up cost per service visit, degradation parameters that are not known in advance | A network of assets at different sites, not one machine | Verleijsdonk et al. 2024 [P] |
| Aircraft engines | Maintenance of turbofan engines planned from predicted remaining useful life | Prognostics replace direct inspection of degradation | Lee & Mitici 2023 [S] |
| Civil infrastructure | Multi-component structures with inspection and maintenance decisions per component | Partial observability and very large action spaces are the main difficulty | Andriotis & Papakonstantinou 2019 [P]; Andriotis & Papakonstantinou 2020 [P] |

## Real conditions, and where this project puts them

Olde Keizer et al. (2017) [A] classify the dependences between components as economic, structural, stochastic and, as their addition, resource dependence ("shared spares, tools, or maintenance workers").

| Condition in practice | Dependence type | In the paper's model | In this project |
|---|---|---|---|
| A visit costs something whatever is replaced (team, vessel, tool shutdown) | Economic | Only as a discount in one two-component example | Set-up cost in `gp_K6s`; varied in E11 |
| Loads or shocks that hit every component | Stochastic | Yes, the shared process | Share of shared degradation varied in E11 |
| Limited crews or spare parts per visit | Resource | No | Cap on replacements per inspection, E14 |
| Downtime costs more at some times than others (demand, WIP, season) | – | No, c_D is constant | Production calendar, E13 |
| Degradation parameters are estimates | – | No, the true parameters are used | Train or tune on one model, test on another, E12 |
| Policies must be explainable to operators | – | Not discussed | Rules extracted from the learned policy, E15 |

## What the literature says about RL against rules

- **Gains are reported against baselines of very different strength.** Saifullah et al. (2024) [P] report an optimised condition-based baseline 7.5% more expensive than their agent and an agency rule-based policy 31% more expensive. Andriotis & Papakonstantinou (2019) [P] state that their method "outperforms optimized baselines that are based on time-based, condition-based and periodic policies". How well a threshold baseline was tuned is often not reported; the review by Borsotti et al. (2026) [P] lists incomplete reporting of baseline tuning and random seeds among the threats to validity.
- **The optimal policy can be of threshold type.** Verleijsdonk et al. (2024) [P] show this for their set-up-cost model with known parameters, and initialise their deep RL policy with a two-threshold control-limit heuristic. They also find that knowing the true degradation parameters "yields only marginal cost benefits".
- **Matching, not beating, is a known outcome elsewhere.** In inventory control, Gijsbrechts et al. (2022) [A] conclude that their deep RL agent "can match the performance of the state-of-the-art heuristics" and that the "initial tuning was computationally demanding".
- **Open problems named by a recent review** (Borsotti et al. 2026 [P], offshore wind): binary repair decisions instead of multi-level or imperfect repair, black-box policies that operators cannot audit, and sample inefficiency.

Where this project stands *(inference)*: its refined DDQN matches carefully tuned threshold rules on the paper's kind of problem. The experiments that follow measure how much room there is above the rules (E10), and test the conditions in the second table, none of which is new in itself, against rules that are given the same information.

## References

- Andriotis, C. P., & Papakonstantinou, K. G. (2019). Managing engineering systems with large state and action spaces through deep reinforcement learning. *Reliability Engineering & System Safety*, 191. arXiv:1811.02052.
- Andriotis, C. P., & Papakonstantinou, K. G. (2020). Deep reinforcement learning driven inspection and maintenance planning under incomplete information and constraints. arXiv:2007.01380.
- Borsotti, M., Jiang, X., & Negenborn, R. R. (2026). Review of deep reinforcement learning for offshore wind farm maintenance planning. *Wind Energy Science*, 11, 1185–1204. https://doi.org/10.5194/wes-11-1185-2026
- Gijsbrechts, J., Boute, R. N., Van Mieghem, J. A., & Zhang, D. J. (2022). Can deep reinforcement learning improve inventory management? Performance on lost sales, dual-sourcing, and multi-echelon problems. *Manufacturing & Service Operations Management*, 24(3), 1349–1368. https://doi.org/10.1287/msom.2021.1064
- Huang, J., Chang, Q., & Arinez, J. (2020). Deep reinforcement learning based preventive maintenance policy for serial production lines. *Expert Systems with Applications*, 160, 113701. https://doi.org/10.1016/j.eswa.2020.113701
- Kuhnle, A., Jakubik, J., & Lanza, G. (2019). Reinforcement learning for opportunistic maintenance optimization. *Production Engineering*, 13, 33–41. https://doi.org/10.1007/s11740-018-0855-7
- Lee, J., & Mitici, M. (2023). Deep reinforcement learning for predictive aircraft maintenance using probabilistic remaining-useful-life prognostics. *Reliability Engineering & System Safety*, 230, 108908. https://doi.org/10.1016/j.ress.2022.108908
- Leenen, C., Geurtsen, M., Adan, I., & Atan, Z. (2024). Maintenance planning with deterioration by a reinforcement learning approach – a semiconductor simulation study. *Proceedings of the 2024 Winter Simulation Conference*.
- Olde Keizer, M. C. A., Flapper, S. D. P., & Teunter, R. H. (2017). Condition-based maintenance policies for systems with multiple dependent components: A review. *European Journal of Operational Research*, 261(2), 405–420. https://doi.org/10.1016/j.ejor.2017.02.044
- Pinciroli, L., Baraldi, P., Ballabio, G., Compare, M., & Zio, E. (2021). Deep reinforcement learning based on proximal policy optimization for the maintenance of a wind farm with multiple crews. *Energies*, 14(20), 6743. https://doi.org/10.3390/en14206743
- Saifullah, M., Papakonstantinou, K. G., Bhattacharya, A., Stoffels, S. M., & Andriotis, C. P. (2024). Multi-agent deep reinforcement learning with centralized training and decentralized execution for transportation infrastructure management. arXiv:2401.12455 (version 2, 2026).
- Tian, Z., Jin, T., Wu, B., & Ding, F. (2011). Condition based maintenance optimization for wind power generation systems under continuous monitoring. *Renewable Energy*, 36(5), 1502–1509. https://doi.org/10.1016/j.renene.2010.10.028
- Valet, A., Altenmüller, T., Waschneck, B., May, M. C., Kuhnle, A., & Lanza, G. (2022). Opportunistic maintenance scheduling with deep reinforcement learning. *Journal of Manufacturing Systems*.
- Verleijsdonk, P., Drent, C., Kapodistria, S., & van Jaarsveld, W. (2024). Maintenance optimization for asset networks with unknown degradation parameters. arXiv:2410.18246 (version 3, 2026).
- Yao, X., Fernández-Gaucherand, E., Fu, M. C., & Marcus, S. I. (2004). Optimal preventive maintenance scheduling in semiconductor manufacturing. *IEEE Transactions on Semiconductor Manufacturing*. https://doi.org/10.1109/TSM.2004.831948
- Zhang, N., & Si, W. (2020). Deep reinforcement learning for condition-based maintenance planning of multi-component systems under dependent competing risks. *Reliability Engineering & System Safety*, 203, 107094. https://doi.org/10.1016/j.ress.2020.107094

**Not yet confirmed against the publisher's page:** the author list, volume and pages of Valet et al. (2022); the volume and pages of Yao et al. (2004), read here from the authors' preprint; the content of Pinciroli et al. (2021), Kuhnle et al. (2019) and Lee & Mitici (2023), which is taken from how other papers describe them; and the first names in the Valet et al. entry. These entries should be checked before they are cited in the final presentation.
