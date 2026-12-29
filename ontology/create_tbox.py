"""Generazione della TBox OWL DL e delle regole SWRL per SafeRx.

Uso:
    python -m ontology.create_tbox
"""

from __future__ import annotations

from pathlib import Path

from owlready2 import (
    AllDisjoint,
    Imp,
    ObjectProperty,
    SymmetricProperty,
    Thing,
    get_ontology,
    sync_reasoner,
)

ONTOLOGY_IRI = "http://saferx.uniba.it/ontology/saferx.owl"
TBOX_PATH = Path(__file__).resolve().parent / "saferx_tbox.owl"


def build_tbox(out_path: Path = TBOX_PATH, verify_with_reasoner: bool = True) -> Path:
    """Costruisce la TBox OWL 2 + regole SWRL di SafeRx e la salva su disco."""
    onto = get_ontology(ONTOLOGY_IRI)

    with onto:
        # ------------------------------------------------------------------
        # 1. Gerarchia delle Classi (TBox)
        # ------------------------------------------------------------------
        class Farmaco(Thing):
            pass

        class EntitaBiologica(Thing):
            pass

        class ClasseATC(Thing):
            pass

        class ClasseATC_L1(ClasseATC):
            pass

        class ClasseATC_L2(ClasseATC_L1):
            pass

        class ClasseATC_L3(ClasseATC_L2):
            pass

        class ClasseATC_L4(ClasseATC_L3):
            pass

        class ClasseATC_L5(ClasseATC_L4):
            pass

        # Gerarchia Enzimi (CYP450)
        class Enzima(EntitaBiologica):
            pass

        class EnzimaCYP450(Enzima):
            pass

        class CYP3A4(EnzimaCYP450):
            pass

        class CYP2D6(EnzimaCYP450):
            pass

        class CYP2C9(EnzimaCYP450):
            pass

        class CYP2C19(EnzimaCYP450):
            pass

        class CYP1A2(EnzimaCYP450):
            pass

        class AltroEnzimaCYP(EnzimaCYP450):
            pass

        # Gerarchia Target Proteici
        class TargetProteico(EntitaBiologica):
            pass

        class CanaleIonico(TargetProteico):
            pass

        class CanaleHERG(CanaleIonico):
            pass

        class RecettoreGPCR(TargetProteico):
            pass

        class Chinasi(TargetProteico):
            pass

        class Trasportatore(TargetProteico):
            pass

        class RecettoreNucleare(TargetProteico):
            pass

        class AltroTarget(TargetProteico):
            pass

        # ------------------------------------------------------------------
        # 2. Object Properties e Caratteristiche Logiche
        # ------------------------------------------------------------------
        class agisceSu(ObjectProperty):
            domain = [Farmaco]
            range = [EntitaBiologica]

        class subisceAzioneDa(ObjectProperty):
            domain = [EntitaBiologica]
            range = [Farmaco]
            inverse_property = agisceSu

        class inibisce(agisceSu):
            domain = [Farmaco]
            range = [EntitaBiologica]

        class inibitoDa(subisceAzioneDa):
            domain = [EntitaBiologica]
            range = [Farmaco]
            inverse_property = inibisce

        class induce(agisceSu):
            domain = [Farmaco]
            range = [EntitaBiologica]

        class indottoDa(subisceAzioneDa):
            domain = [EntitaBiologica]
            range = [Farmaco]
            inverse_property = induce

        class metabolizzatoDa(ObjectProperty):
            domain = [Farmaco]
            range = [Enzima]

        class metabolizza(ObjectProperty):
            domain = [Enzima]
            range = [Farmaco]
            inverse_property = metabolizzatoDa

        class haTarget(agisceSu):
            domain = [Farmaco]
            range = [TargetProteico]

        class targetDi(subisceAzioneDa):
            domain = [TargetProteico]
            range = [Farmaco]
            inverse_property = haTarget

        class appartieneAClasseATC(ObjectProperty):
            domain = [Farmaco]
            range = [ClasseATC]

        class interagisceCon(ObjectProperty, SymmetricProperty):
            domain = [Farmaco]
            range = [Farmaco]

        class rischioAccumulo(ObjectProperty):
            domain = [Farmaco]
            range = [Farmaco]

        class rischioSinergia(ObjectProperty, SymmetricProperty):
            domain = [Farmaco]
            range = [Farmaco]

        # ------------------------------------------------------------------
        # 3. Classi Definite (EquivalentTo)
        # ------------------------------------------------------------------
        class InibitoreCYP3A4(Farmaco):
            equivalent_to = [Farmaco & inibisce.some(CYP3A4)]

        class SubstratoCYP3A4(Farmaco):
            equivalent_to = [Farmaco & metabolizzatoDa.some(CYP3A4)]

        class InibitoreCYP2D6(Farmaco):
            equivalent_to = [Farmaco & inibisce.some(CYP2D6)]

        class SubstratoCYP2D6(Farmaco):
            equivalent_to = [Farmaco & metabolizzatoDa.some(CYP2D6)]

        class InibitoreCYP2C9(Farmaco):
            equivalent_to = [Farmaco & inibisce.some(CYP2C9)]

        class SubstratoCYP2C9(Farmaco):
            equivalent_to = [Farmaco & metabolizzatoDa.some(CYP2C9)]

        class FarmacoRischioCardiotossico(Farmaco):
            equivalent_to = [Farmaco & agisceSu.some(CanaleHERG)]

        class FarmacoConTargetIonico(Farmaco):
            equivalent_to = [Farmaco & haTarget.some(CanaleIonico)]

        # ------------------------------------------------------------------
        # 4. Assiomi di Disgiunzione
        # ------------------------------------------------------------------
        AllDisjoint([Farmaco, EntitaBiologica, ClasseATC])
        AllDisjoint([Enzima, TargetProteico])
        AllDisjoint([CYP3A4, CYP2D6, CYP2C9, CYP2C19, CYP1A2, AltroEnzimaCYP])
        AllDisjoint(
            [
                CanaleIonico,
                RecettoreGPCR,
                Chinasi,
                Trasportatore,
                RecettoreNucleare,
                AltroTarget,
            ]
        )

        # ------------------------------------------------------------------
        # 5. Regole SWRL (Conflitto Farmacocinetico e Farmacodinamico)
        # ------------------------------------------------------------------
        rule_pk = Imp()
        rule_pk.set_as_rule(
            "Farmaco(?d1), Farmaco(?d2), Enzima(?e), "
            "inibisce(?d1, ?e), metabolizzatoDa(?d2, ?e) "
            "-> rischioAccumulo(?d1, ?d2)"
        )

        rule_pd_target = Imp()
        rule_pd_target.set_as_rule(
            "Farmaco(?d1), Farmaco(?d2), TargetProteico(?t), "
            "haTarget(?d1, ?t), haTarget(?d2, ?t) "
            "-> rischioSinergia(?d1, ?d2)"
        )

        rule_pd_atc = Imp()
        rule_pd_atc.set_as_rule(
            "Farmaco(?d1), Farmaco(?d2), ClasseATC_L4(?c), "
            "appartieneAClasseATC(?d1, ?c), appartieneAClasseATC(?d2, ?c) "
            "-> rischioSinergia(?d1, ?d2)"
        )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    onto.save(file=str(out_path), format="rdfxml")
    print(f"[create_tbox] TBox salvata in {out_path}")

    if verify_with_reasoner:
        print("[create_tbox] Verifica consistenza TBox con HermiT...")
        with onto:
            sync_reasoner(infer_property_values=True)
        unsat = list(onto.inconsistent_classes())
        if unsat:
            raise RuntimeError(f"Classi insoddisfacibili trovate nella TBox: {unsat}")
        print(
            f"[create_tbox] TBox consistente! "
            f"Classi: {len(list(onto.classes()))}, "
            f"ObjectProperties: {len(list(onto.object_properties()))}, "
            f"Regole SWRL: {len(list(onto.rules()))}"
        )

    return out_path


if __name__ == "__main__":
    build_tbox()
