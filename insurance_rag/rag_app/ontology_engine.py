from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Iterable

from rdflib import BNode, Graph, Literal, RDF, RDFS, OWL, URIRef
from rdflib.namespace import XSD


class OntologyEngine:

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.asserted = Graph()
        self.graph = Graph()
        self.reasoning_status = "Not run"
        self.namespace = ""
        self.load(self.path)

    @staticmethod
    def local_name(value: Any) -> str:
        raw = str(value)
        if "#" in raw:
            raw = raw.rsplit("#", 1)[-1]
        elif "/" in raw:
            raw = raw.rstrip("/").rsplit("/", 1)[-1]
        raw = raw.replace("_", " ")
        raw = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", raw)
        return raw.strip() or str(value)

    def load(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Ontology file not found: {self.path}")
        parsed = Graph()
        parsed.parse(str(self.path))
        self.asserted = parsed
        self.graph = Graph()
        for triple in parsed:
            self.graph.add(triple)
        namespaces = list(parsed.namespaces())
        insurance_ns = next((str(ns) for prefix, ns in namespaces if prefix == ""), "")
        if not insurance_ns:
            insurance_ns = next(
                (str(ns) for _, ns in namespaces if "insurance-pyramid" in str(ns)), ""
            )
        self.namespace = insurance_ns
        self._apply_reasoning()

    def _apply_reasoning(self) -> None:
        try:
            from owlrl import DeductiveClosure, OWLRL_Semantics

            DeductiveClosure(OWLRL_Semantics).expand(self.graph)
            self.reasoning_status = "OWL 2 RL rule closure applied (owlrl)"
        except ImportError:
            self._apply_subclass_closure()
            self.reasoning_status = "Fallback: transitive rdfs:subClassOf closure only (install owlrl for OWL 2 RL)"
        except Exception as exc:  # Keep the application usable if an axiom is not supported.
            self.graph = Graph()
            for triple in self.asserted:
                self.graph.add(triple)
            self._apply_subclass_closure()
            self.reasoning_status = f"Fallback after OWL-RL error: {type(exc).__name__}; subclass closure only"

    def _apply_subclass_closure(self) -> None:
        changed = True
        while changed:
            changed = False
            current = list(self.graph.subject_objects(RDFS.subClassOf))
            parents: dict[Any, set[Any]] = {}
            for child, parent in current:
                if isinstance(child, URIRef) and isinstance(parent, URIRef):
                    parents.setdefault(child, set()).add(parent)
            additions = set()
            for child, mids in parents.items():
                for mid in mids:
                    for parent in parents.get(mid, set()):
                        if child != parent and (child, RDFS.subClassOf, parent) not in self.graph:
                            additions.add((child, RDFS.subClassOf, parent))
            for triple in additions:
                self.graph.add(triple)
                changed = True

    def _named_individuals(self) -> set[URIRef]:
        individuals = {
            subject
            for subject in self.graph.subjects(RDF.type, OWL.NamedIndividual)
            if isinstance(subject, URIRef)
        }
        classes = {
            subject
            for class_type in (OWL.Class, RDFS.Class)
            for subject in self.graph.subjects(RDF.type, class_type)
            if isinstance(subject, URIRef)
        }
        for subject, class_uri in self.graph.subject_objects(RDF.type):
            if isinstance(subject, URIRef) and isinstance(class_uri, URIRef) and class_uri in classes:
                if subject not in classes:
                    individuals.add(subject)
        return individuals

    def _named_entities(self) -> list[URIRef]:
        entity_types = (OWL.Class, RDFS.Class, OWL.ObjectProperty, OWL.DatatypeProperty)
        found: set[URIRef] = set(self._named_individuals())
        for entity_type in entity_types:
            for subject in self.graph.subjects(RDF.type, entity_type):
                if isinstance(subject, URIRef):
                    found.add(subject)
        return sorted(found, key=lambda item: self.local_name(item).casefold())

    def _first_literal(self, subject: Any, predicate: Any) -> str | None:
        value = next(iter(self.graph.objects(subject, predicate)), None)
        return str(value) if value is not None else None

    def _is_entity_uri(self, value: Any) -> bool:
        return isinstance(value, URIRef)

    def _restriction_description(self, node: Any) -> str | None:
        if not isinstance(node, BNode) or (node, RDF.type, OWL.Restriction) not in self.graph:
            return None
        prop = next(iter(self.graph.objects(node, OWL.onProperty)), None)
        if prop is None:
            return None
        prop_name = self.local_name(prop)
        clauses: list[str] = []
        for predicate, phrase in (
            (OWL.someValuesFrom, "some value from"),
            (OWL.allValuesFrom, "only values from"),
            (OWL.hasValue, "has value"),
            (OWL.minCardinality, "minimum cardinality"),
            (OWL.maxCardinality, "maximum cardinality"),
            (OWL.cardinality, "exact cardinality"),
            (OWL.minQualifiedCardinality, "minimum qualified cardinality"),
            (OWL.maxQualifiedCardinality, "maximum qualified cardinality"),
            (OWL.qualifiedCardinality, "exact qualified cardinality"),
        ):
            for value in self.graph.objects(node, predicate):
                pretty = self.local_name(value) if isinstance(value, URIRef) else str(value)
                clauses.append(f"{phrase} {pretty}")
        if not clauses:
            return f"restriction on {prop_name}"
        return f"{prop_name}: " + "; ".join(clauses)

    def _entity_type_names(self, entity: URIRef) -> list[str]:
        known = {OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty, OWL.NamedIndividual}
        return sorted(
            {self.local_name(value) for value in self.graph.objects(entity, RDF.type) if value not in known},
            key=str.casefold,
        )

    def build_entries(self) -> list[dict[str, Any]]:
        entries: list[dict[str, Any]] = []
        for entity in self._named_entities():
            name = self.local_name(entity)
            types = self._entity_type_names(entity)
            lines = [f"Ontology entity: {name}."]
            if types:
                lines.append("Entity type: " + ", ".join(types) + ".")
            comment = self._first_literal(entity, RDFS.comment)
            if comment:
                lines.append("Definition/comment: " + comment)
            label = self._first_literal(entity, RDFS.label)
            if label and label.casefold() != name.casefold():
                lines.append("Label: " + label)

            if (entity, RDF.type, OWL.Class) in self.graph:
                parents = sorted(
                    self.local_name(parent)
                    for parent in self.graph.objects(entity, RDFS.subClassOf)
                    if isinstance(parent, URIRef)
                )
                if parents:
                    lines.append("Subclass of: " + ", ".join(parents) + ".")
                restrictions = [
                    self._restriction_description(value)
                    for value in self.graph.objects(entity, RDFS.subClassOf)
                ]
                restrictions = [value for value in restrictions if value]
                if restrictions:
                    lines.append("OWL restrictions: " + "; ".join(restrictions) + ".")
                children = sorted(
                    self.local_name(child)
                    for child in self.graph.subjects(RDFS.subClassOf, entity)
                    if isinstance(child, URIRef)
                )
                if children:
                    lines.append("Known subclasses: " + ", ".join(children) + ".")

            if (entity, RDF.type, OWL.ObjectProperty) in self.graph or (
                entity, RDF.type, OWL.DatatypeProperty
            ) in self.graph:
                for predicate, heading in ((RDFS.domain, "Domain"), (RDFS.range, "Range"), (OWL.inverseOf, "Inverse property")):
                    values = [self.local_name(value) for value in self.graph.objects(entity, predicate)]
                    if values:
                        lines.append(f"{heading}: " + ", ".join(values) + ".")

            if entity in self._named_individuals() or types:
                relations: list[str] = []
                for predicate, value in self.graph.predicate_objects(entity):
                    if predicate in (RDF.type, RDFS.label, RDFS.comment) or not isinstance(predicate, URIRef):
                        continue
                    if isinstance(value, URIRef):
                        rendered = self.local_name(value)
                    elif isinstance(value, Literal):
                        rendered = str(value)
                    else:
                        continue
                    relations.append(f"{self.local_name(predicate)} -> {rendered}")
                if relations:
                    lines.append("Relations and values: " + "; ".join(sorted(set(relations))) + ".")

            entries.append(
                {
                    "text": "\n".join(lines),
                    "metadata": {"entity_uri": str(entity), "entity_name": name},
                }
            )
        return entries

    def _render_triple(self, subject: Any, predicate: Any, obj: Any) -> str | None:
        if not isinstance(subject, URIRef) or not isinstance(predicate, URIRef):
            return None
        if isinstance(obj, URIRef):
            object_text = self.local_name(obj)
        elif isinstance(obj, Literal):
            object_text = str(obj)
        else:
            return None
        statement = f"{self.local_name(subject)} --{self.local_name(predicate)}--> {object_text}"
        if (subject, predicate, obj) not in self.asserted:
            statement += " [inferred by OWL-RL/subclass rules]"
        return statement

    def context_for_seeds(self, seeds: Iterable[str], max_facts: int = 36) -> list[str]:
        seed_nodes = {URIRef(value) for value in seeds if value}
        if not seed_nodes:
            return []
        facts: list[str] = []
        seen: set[str] = set()

        def add_triple(subject: Any, predicate: Any, obj: Any) -> None:
            rendered = self._render_triple(subject, predicate, obj)
            if rendered and rendered not in seen and len(facts) < max_facts:
                seen.add(rendered)
                facts.append(rendered)

        for seed in sorted(seed_nodes, key=str):
            for subject, predicate, obj in self.graph.triples((None, None, seed)):
                add_triple(subject, predicate, obj)

        frontier = set(seed_nodes)
        visited = set(seed_nodes)
        for _depth in range(4):
            next_frontier: set[URIRef] = set()
            for node in sorted(frontier, key=str):
                for subject, predicate, obj in self.graph.triples((node, None, None)):
                    add_triple(subject, predicate, obj)
                    if (
                        isinstance(predicate, URIRef)
                        and (predicate, RDF.type, OWL.ObjectProperty) in self.graph
                        and isinstance(obj, URIRef)
                        and obj not in visited
                    ):
                        next_frontier.add(obj)
                    if len(facts) >= max_facts:
                        return facts
            frontier = next_frontier - visited
            visited.update(frontier)
            if not frontier:
                break
        return facts[:max_facts]

    def summary(self) -> dict[str, Any]:
        counts = {
            "classes": sum(1 for _ in self.graph.subjects(RDF.type, OWL.Class) if isinstance(_, URIRef)),
            "object_properties": sum(1 for _ in self.graph.subjects(RDF.type, OWL.ObjectProperty) if isinstance(_, URIRef)),
            "data_properties": sum(1 for _ in self.graph.subjects(RDF.type, OWL.DatatypeProperty) if isinstance(_, URIRef)),
            "individuals": len(self._named_individuals()),
            "triples_asserted": len(self.asserted),
            "triples_after_reasoning": len(self.graph),
        }
        return {**counts, "reasoning": self.reasoning_status, "namespace": self.namespace}

    def overview_context(self, max_chars: int = 22000) -> tuple[str, bool]:
        summary = self.summary()
        lines: list[str] = [
            f"SOURCE FILE: {self.path.name}",
            f"ONTOLOGY NAMESPACE: {summary['namespace'] or 'not declared'}",
            f"REASONING STATUS: {summary['reasoning']}",
            "STRUCTURAL COUNTS:",
            f"- Named classes: {summary['classes']}",
            f"- Object properties: {summary['object_properties']}",
            f"- Datatype properties: {summary['data_properties']}",
            f"- Named individuals: {summary['individuals']}",
            f"- Asserted RDF triples: {summary['triples_asserted']}",
            f"- Triples after reasoning: {summary['triples_after_reasoning']}",
            "",
            "ONTOLOGY METADATA:",
        ]

        ontology_nodes = sorted(
            (node for node in self.graph.subjects(RDF.type, OWL.Ontology) if isinstance(node, URIRef)),
            key=str,
        )
        if ontology_nodes:
            for node in ontology_nodes:
                lines.append(f"- Ontology identifier: {node}")
                for predicate in (RDFS.label, RDFS.comment, OWL.versionInfo, OWL.imports):
                    for value in self.graph.objects(node, predicate):
                        lines.append(f"  - {self.local_name(predicate)}: {value}")
        else:
            lines.append("- No explicit owl:Ontology header found.")

        def add_section(title: str, records: list[str]) -> None:
            lines.extend(["", title])
            if records:
                lines.extend(records)
            else:
                lines.append("- None declared.")

        classes = sorted(
            (item for item in self.graph.subjects(RDF.type, OWL.Class) if isinstance(item, URIRef)),
            key=lambda item: self.local_name(item).casefold(),
        )
        class_records: list[str] = []
        for entity in classes:
            name = self.local_name(entity)
            record = [f"CLASS {name}"]
            label = self._first_literal(entity, RDFS.label)
            comment = self._first_literal(entity, RDFS.comment)
            if label:
                record.append(f"label={label}")
            if comment:
                record.append(f"definition={comment}")
            parents = sorted(
                self.local_name(value)
                for value in self.graph.objects(entity, RDFS.subClassOf)
                if isinstance(value, URIRef)
            )
            if parents:
                record.append("subclass of=" + ", ".join(parents))
            restrictions = [
                self._restriction_description(value)
                for value in self.graph.objects(entity, RDFS.subClassOf)
            ]
            restrictions = [value for value in restrictions if value]
            if restrictions:
                record.append("OWL restrictions=" + "; ".join(restrictions))
            equivalent = sorted(
                self.local_name(value)
                for predicate in (OWL.equivalentClass, OWL.disjointWith)
                for value in self.graph.objects(entity, predicate)
                if isinstance(value, URIRef)
            )
            if equivalent:
                record.append("equivalence/disjointness links=" + ", ".join(equivalent))
            class_records.append("- " + "; ".join(record))
        add_section("CLASSES AND CLASS AXIOMS:", class_records)

        for rdf_type, section_title, label in (
            (OWL.ObjectProperty, "OBJECT PROPERTIES:", "OBJECT PROPERTY"),
            (OWL.DatatypeProperty, "DATATYPE PROPERTIES:", "DATATYPE PROPERTY"),
        ):
            properties = sorted(
                (item for item in self.graph.subjects(RDF.type, rdf_type) if isinstance(item, URIRef)),
                key=lambda item: self.local_name(item).casefold(),
            )
            records: list[str] = []
            for prop in properties:
                parts = [f"{label} {self.local_name(prop)}"]
                for predicate, heading in (
                    (RDFS.domain, "domain"),
                    (RDFS.range, "range"),
                    (OWL.inverseOf, "inverse of"),
                    (RDFS.subPropertyOf, "subproperty of"),
                ):
                    values = sorted(
                        self.local_name(value) if isinstance(value, URIRef) else str(value)
                        for value in self.graph.objects(prop, predicate)
                    )
                    if values:
                        parts.append(f"{heading}={', '.join(values)}")
                comment = self._first_literal(prop, RDFS.comment)
                if comment:
                    parts.append(f"definition={comment}")
                records.append("- " + "; ".join(parts))
            add_section(section_title, records)

        individuals = sorted(self._named_individuals(), key=lambda item: self.local_name(item).casefold())
        individual_records: list[str] = []
        for entity in individuals:
            parts = [f"INDIVIDUAL {self.local_name(entity)}"]
            entity_types = sorted(
                self.local_name(value)
                for value in self.graph.objects(entity, RDF.type)
                if value not in (OWL.NamedIndividual, OWL.Class, OWL.ObjectProperty, OWL.DatatypeProperty)
                and isinstance(value, URIRef)
            )
            if entity_types:
                parts.append("types=" + ", ".join(entity_types))
            for predicate, value in sorted(
                self.graph.predicate_objects(entity),
                key=lambda pair: (self.local_name(pair[0]).casefold(), str(pair[1]).casefold()),
            ):
                if predicate in (RDF.type, RDFS.label, RDFS.comment) or not isinstance(predicate, URIRef):
                    continue
                if isinstance(value, URIRef):
                    rendered_value = self.local_name(value)
                elif isinstance(value, Literal):
                    rendered_value = str(value)
                else:
                    continue
                assertion_status = "asserted" if (entity, predicate, value) in self.asserted else "inferred"
                parts.append(f"{self.local_name(predicate)}={rendered_value} ({assertion_status})")
            individual_records.append("- " + "; ".join(parts))
        add_section("NAMED INDIVIDUALS AND THEIR FACTS:", individual_records)
        inverse_records: list[str] = []
        for prop in sorted(
            (item for item in self.graph.subjects(RDF.type, OWL.ObjectProperty) if isinstance(item, URIRef)),
            key=lambda item: self.local_name(item).casefold(),
        ):
            for subject, obj in self.graph.subject_objects(prop):
                if isinstance(subject, URIRef) and isinstance(obj, URIRef):
                    status = "asserted" if (subject, prop, obj) in self.asserted else "inferred"
                    inverse_records.append(
                        f"- {self.local_name(subject)} --{self.local_name(prop)}--> "
                        f"{self.local_name(obj)} ({status})"
                    )
        add_section("ASSERTED/INFERRED OBJECT RELATIONSHIPS:", inverse_records)

        full_text = "\n".join(lines)
        was_truncated = len(full_text) > max_chars
        if was_truncated:
            full_text = full_text[:max_chars].rsplit("\n", 1)[0]
            full_text += (
                "\n\nNOTE: The structured extract was truncated to fit the model context. "
                "The structural counts above describe the full loaded graph, but some later records may be omitted."
            )
        return full_text, was_truncated
