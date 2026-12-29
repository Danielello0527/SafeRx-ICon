# Casi Cold-Drug Spiegabili dalla Knowledge Base (L1 < 0.45 → L3 >= 0.55)

| Farmaco 1 | Farmaco 2 | P(DDI) L1 (RDKit) | P(DDI) L3 (KB Ragionata) | Spiegazione Ontologica (OWL + SWRL) |
| :--- | :--- | :---: | :---: | :--- |
| Amitriptyline (`DB00321`) | Bupropion (`DB01156`) | 0.4200 | **0.6700** | SWRL: rischioSinergia (target condiviso o stessa classe ATC L4) | Target proteici condivisi: Sodium-dependent noradrenaline transporter, Potassium voltage-gated channel subfamily H member 2, Alpha-1A adrenergic receptor | Entrambi classificati come FarmacoRischioCardiotossico (CanaleHERG) |
| Mirtazapine (`DB00370`) | Carbamazepine (`DB00564`) | 0.3500 | **0.6000** | SWRL: rischioSinergia (target condiviso o stessa classe ATC L4) | Target proteici condivisi: Histamine H1 receptor |
| Chlorpromazine (`DB00477`) | Ergometrine (`DB01253`) | 0.3900 | **0.6200** | SWRL: rischioSinergia (target condiviso o stessa classe ATC L4) | Target proteici condivisi: 5-hydroxytryptamine receptor 2A, Alpha-2B adrenergic receptor, Alpha-1B adrenergic receptor |
| Bupropion (`DB01156`) | Vortioxetine (`DB09068`) | 0.4200 | **0.6400** | SWRL: rischioSinergia (target condiviso o stessa classe ATC L4) | Target proteici condivisi: Sodium-dependent serotonin transporter | Classi ATC condivise: ATC_N06AX |
| Amitriptyline (`DB00321`) | Carbamazepine (`DB00564`) | 0.4200 | **0.6300** | SWRL: rischioSinergia (target condiviso o stessa classe ATC L4) | Target proteici condivisi: Sodium channel protein type 9 subunit alpha, Sodium-dependent serotonin transporter, Sodium channel protein type 5 subunit alpha |
| Quinidine (`DB00908`) | Ivabradine (`DB09083`) | 0.4200 | **0.5900** | SWRL: rischioSinergia (target condiviso o stessa classe ATC L4) | Target proteici condivisi: Potassium/sodium hyperpolarization-activated cyclic nucleotide-gated channel 4 |
| Norepinephrine (`DB00368`) | Acebutolol (`DB01193`) | 0.4200 | **0.5800** | SWRL: rischioSinergia (target condiviso o stessa classe ATC L4) | Target proteici condivisi: Beta-2 adrenergic receptor, Beta-1 adrenergic receptor |
| Panobinostat (`DB06603`) | Idelalisib (`DB09054`) | 0.4200 | **0.5600** | SWRL: rischioSinergia (target condiviso o stessa classe ATC L4) | Target proteici condivisi: Phosphatidylinositol 3-kinase catalytic subunit type 3 |
