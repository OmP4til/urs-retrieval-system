"""
Tests for who a URS is from and what it is about (utils/document_profiles.py).

No database: the in-memory store follows the same rules as the PostgreSQL one.

    python tests/test_document_profiles.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils.document_profiles import (InMemoryDocumentProfileStore, clean_customer, customer_key,
                                     customer_names, name_on_file, preference_for)


def profiles(**by_name):
    return {f'{name}.docx': {'customer': customer, 'machine_types': list(machines)}
            for name, (customer, machines) in by_name.items()}


def test_names_are_tidied():
    assert clean_customer('  Zydus\t Lifesciences ') == 'Zydus Lifesciences'
    assert clean_customer('   ') is None and clean_customer(None) is None


def test_case_spacing_and_punctuation_do_not_make_a_new_customer():
    assert customer_key('Cipla Ltd.') == customer_key('cipla  ltd')
    assert customer_key('Cipla') != customer_key('Zydus')


def test_saving_reuses_the_spelling_on_file():
    store = InMemoryDocumentProfileStore()
    store.save('a.docx', 'Zydus')
    assert store.save('b.docx', 'ZYDUS ')['customer'] == 'Zydus'
    assert customer_names(store.all()) == ['Zydus']


def test_leaving_a_part_out_keeps_it():
    store = InMemoryDocumentProfileStore()
    store.save('a.docx', 'Zydus', ['Coater'])
    assert store.save('a.docx') == {'customer': 'Zydus', 'machine_types': ['Coater']}
    assert store.save('a.docx', None, []) == {'customer': 'Zydus', 'machine_types': []}


def test_customers_are_listed_once_in_alphabetical_order():
    found = profiles(a=('zydus', []), b=('Cipla', []), c=(None, ['Coater']))
    assert customer_names(found) == ['Cipla', 'zydus']


def test_a_name_read_from_a_file_becomes_the_one_on_file():
    names = ['ALPHA PHARMACEUTICALS LIMITED', 'Beta', 'Gamma North', 'Gamma South']
    assert name_on_file('Alpha', names) == 'ALPHA PHARMACEUTICALS LIMITED'
    assert name_on_file('BETA', names) == 'Beta'
    assert name_on_file('Gamma', names) == 'Gamma'          # two could be meant: do not choose
    assert name_on_file('Alp', names) == 'Alp'              # whole words only
    assert name_on_file('  ', names) is None


def test_preference_separates_the_same_customer_from_the_same_machine():
    found = profiles(new=('Zydus', ['Coater']), old=('zydus', ['Granulator']),
                     other=('Cipla', ['Coater']), unrelated=('IGL', ['Granulator']))
    preference = preference_for('new.docx', found)

    assert preference['customer_documents'] == ['old.docx']
    assert preference['machine_documents'] == ['other.docx']
    assert preference['customers_by_document']['other.docx'] == 'Cipla'
    assert 'new.docx' not in preference['customers_by_document']


def test_nothing_known_means_no_preference():
    found = profiles(new=(None, []), old=('Zydus', ['Coater']))
    assert preference_for('new.docx', found) is None
    assert preference_for('missing.docx', found) is None


def test_without_a_customer_only_the_machine_is_preferred():
    found = profiles(new=(None, ['Coater']), old=(None, ['Coater']))
    preference = preference_for('new.docx', found)
    assert preference['customer_documents'] == []
    assert preference['machine_documents'] == ['old.docx']


# --------------------------------------------------------------------------- #
# Runner
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items())
             if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"  ok    {name}")
        except Exception as exc:  # noqa: BLE001 - report every failure, keep going
            failed += 1
            print(f"  FAIL  {name}: {type(exc).__name__}: {exc}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
