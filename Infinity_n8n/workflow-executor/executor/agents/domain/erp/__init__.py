"""ERP: Oracle, Workday, SAP, NetSuite and the rest.

The point of this package is that there will never be an agent per ERP, per
module, per object. There are far too many, they change, and most of what a
workflow does with one is the same four operations against a different URL.

So the agents here are shaped by *operation* and parameterised by *provider*.
Adding Workday support is a row in a table, not a new block.
"""

from infinity_shared.manifest import DomainSpec

DOMAIN = DomainSpec(
    name="erp",
    label="ERP & Enterprise Systems",
    description="Finance, procurement, HR and workforce systems of record.",
    prompt="""\
ERP work is nearly always the same handful of moves against a system that is
strict about them.

**Read before you write, and write one field.** These objects are validated
server-side and often have dozens of required fields you did not set. Fetch the
record, change what needs changing, send it back.

**Every write needs a business key.** An ERP will create a second purchase order
without complaining if a retry loses the first response. Carry a reference you
can search on to check before creating.

**Submit for approval; never approve.** Approval chains are the control that
makes the system trustworthy. A workflow that routes around them removes the
reason anyone trusts the data.

**Effective dates are not metadata.** In HR especially, a record is true as of a
date. A query without one returns something, and that something is often wrong.

**Expect no agent named after your system.** The blocks here are operations --
query, read, create, update, submit -- with the system chosen by configuration.
If a request names a product, find the operation it needs and set the provider.
""",
)
