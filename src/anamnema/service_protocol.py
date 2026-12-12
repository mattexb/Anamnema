"""What the memory service and its typed client agree on, beyond each route's own model.

``API_VERSION`` is a major version: it changes only with an incompatible change. A route added
later is announced as a capability on the health route, and a client checks the capability a
write needs before it sends that write.
"""

API_VERSION = 1
API_HEADER = "X-Anamnema-API"
REQUEST_HEADER = "X-Anamnema-Request"
RESOLVE_HEADER = "X-Anamnema-Resolve"
# Finish a write the service accepted and has not stored yet, from what it reserved.
FINISH_HEADER = "X-Anamnema-Finish"

CONCEPT_REVIEW = "concept-review"
UNMERGE_ONCE = "unmerge-once"
CHECK_SERVER_MODEL = "check-server-model"
REWORD_ONCE = "reword-once"
REMEMBER_ONCE = "remember-once"
# fit, project, rating, lessons-stopped, the lesson hand writes, identity and clean.
GRAPH_COMMANDS = "graph-commands"
# build-cards and build-lessons on the service's own model, in accepted, drafted and committed
# steps under one request id.
MODEL_JOBS = "model-jobs"
# Picture bytes in bounded chunks: staged uploads published by digest, downloads pinned to one.
PICTURE_BYTES = "picture-bytes"
