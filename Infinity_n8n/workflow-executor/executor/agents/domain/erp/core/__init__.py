"""ERP Core."""

from infinity_shared.manifest import SubdomainSpec

SUBDOMAIN = SubdomainSpec(
    name="core",
    label="ERP Core",
    description="Finance, procurement and supply chain objects in an ERP.",
    covers=['oracle', 'oracle fusion', 'oracle ebs', 'sap', 's/4hana', 'netsuite', 'dynamics', 'dynamics 365', 'odoo', 'infor', 'epicor', 'purchase order', 'requisition', 'general ledger', 'cost center', 'supplier', 'vendor master'],
    prompt="""\
ERP objects are strongly typed and validated on the server. Read the object,
change one field, write it back. Never construct a full record from scratch.

Every write needs a business key you can search on afterwards. An ERP will
happily create a duplicate purchase order if a retry loses the response.

Approval chains exist for a reason. A workflow submits for approval; it does not
approve.
""",
)
