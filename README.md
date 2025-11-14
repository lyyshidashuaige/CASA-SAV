# CASA-SAV
Data Format Description The input data must be in .csv format with the following columns:

sample_id (1st column): Site identifier.

month (2nd column): Sampling month. (Note: The SAV growing season may vary by site).

Variables: FPAR, SOL, T1, T2, CHL_ai, Z, Sal. Please refer to the paper for the specific formulas of these variables.

Biomass_obs: Observed (measured) biomass values.

Data Example:
sample_id	month	FPAR	SOL	T1	T2	CHL_ai	Z	Biomass_obs	Sal
1	1	0.001	525.2928	0.994315674	0.62004012	35.43992278	1.6	0.50559	4.5
1	2	0.0397206	648.0512	0.994315674	0.5	40.34260667	1.6	0.50559	4.5
2	1	0.001	577.9296	0.983089238	0.974956346	3.36	0.66	0.13616	16
2	2	0.029807244	468.288	0.983089238	0.621291329	6	0.66	0.13616	16
2	3	0.06327255	423.1872	0.983089238	0.604056355	15	0.66	0.13616	16
