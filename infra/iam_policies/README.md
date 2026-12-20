# IAM policies

The same policies are in `infra/aws/stack.yaml`; these files are here so they can be read on their own.

| Role | Who uses it | Allowed |
|---|---|---|
| `drivesense-ingest` | the S3 ingest Lambda | read objects under `trips/` in the trips bucket, list that prefix, write to its own log group, and the network-interface calls every Lambda in a VPC needs |
| `drivesense-app` | the EC2 instance | only the AWS managed `AmazonSSMManagedInstanceCore`, so I can open a shell through Session Manager without SSH keys. The services themselves don't call AWS. |

Things I left out on purpose:

- The Lambda can't write to S3 or delete anything there. It only reads what the car uploaded.
- The ENI actions need `"Resource": "*"`; AWS doesn't support narrowing them to one VPC for `Describe`.
- `${aws:PrincipalAccount}` is a policy variable, so the files have no account number in them. IAM only
  accepts a variable in the resource part of an ARN, not in the account field, so the log group ARN
  uses `*` for the account instead (it still names the one log group).
- Neither role can read the database password from anywhere; it is passed as a stack parameter into
  the Lambda environment and the instance's `.env` file. For anything longer-lived than a demo I'd
  move it to Secrets Manager or use IAM database authentication.

The deploy runs as an IAM user with `AdministratorAccess` that is only used to create and delete
the stack.
