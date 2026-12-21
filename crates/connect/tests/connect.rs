// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: See the NOTICE file distributed with this work for additional information regarding copyright ownership
// SPDX-FileContributor: Licensed to the Apache Software Foundation (ASF) under one or more contributor license agreements

//! The Spark Connect server, driven by a gRPC client the way PySpark drives it.

use std::collections::HashMap;
use std::io::Cursor;

use datafusion::arrow::array::RecordBatch;
use datafusion::arrow::ipc::reader::StreamReader;
use datafusion::arrow::util::pretty::pretty_format_batches;
use datafusion_spark_connect::SparkConnectServer;
use datafusion_spark_connect::proto::expression::{
    self as pe, ExprType, literal::LiteralType,
};
use datafusion_spark_connect::proto::relation::RelType;
use datafusion_spark_connect::proto::spark_connect_service_client::SparkConnectServiceClient;
use datafusion_spark_connect::proto::*;
use tokio::net::TcpListener;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::transport::Channel;

const SESSION: &str = "c8a7e0b4-8b4f-4d0e-9d3c-2f5d3f1c9a01";

async fn client() -> SparkConnectServiceClient<Channel> {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(SparkConnectServer::new().into_service())
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    SparkConnectServiceClient::connect(format!("http://{addr}"))
        .await
        .unwrap()
}

fn rel(rel_type: RelType) -> Relation {
    Relation {
        common: None,
        rel_type: Some(rel_type),
    }
}

fn sql(query: &str) -> Relation {
    rel(RelType::Sql(Sql {
        query: query.into(),
        ..Default::default()
    }))
}

fn expr(expr_type: ExprType) -> Expression {
    Expression {
        common: None,
        expr_type: Some(expr_type),
    }
}

fn col(name: &str) -> Expression {
    expr(ExprType::UnresolvedAttribute(pe::UnresolvedAttribute {
        unparsed_identifier: name.into(),
        ..Default::default()
    }))
}

fn long(v: i64) -> Expression {
    expr(ExprType::Literal(pe::Literal {
        literal_type: Some(LiteralType::Long(v)),
        ..Default::default()
    }))
}

fn call(name: &str, args: Vec<Expression>) -> Expression {
    expr(ExprType::UnresolvedFunction(pe::UnresolvedFunction {
        function_name: name.into(),
        arguments: args,
        ..Default::default()
    }))
}

async fn execute(
    client: &mut SparkConnectServiceClient<Channel>,
    root: Relation,
) -> Result<Vec<ExecutePlanResponse>, tonic::Status> {
    let request = ExecutePlanRequest {
        session_id: SESSION.into(),
        plan: Some(Plan {
            op_type: Some(plan::OpType::Root(root)),
        }),
        ..Default::default()
    };
    let mut stream = client.execute_plan(request).await?.into_inner();
    let mut responses = vec![];
    while let Some(r) = stream.message().await? {
        responses.push(r);
    }
    Ok(responses)
}

fn batches(responses: &[ExecutePlanResponse]) -> Vec<RecordBatch> {
    responses
        .iter()
        .filter_map(|r| match &r.response_type {
            Some(execute_plan_response::ResponseType::ArrowBatch(b)) => Some(b),
            _ => None,
        })
        .flat_map(|b| {
            StreamReader::try_new(Cursor::new(b.data.clone()), None)
                .unwrap()
                .map(|b| b.unwrap())
                .collect::<Vec<_>>()
        })
        .collect()
}

fn pretty(responses: &[ExecutePlanResponse]) -> String {
    pretty_format_batches(&batches(responses))
        .unwrap()
        .to_string()
}

#[tokio::test]
async fn runs_sql_and_sends_spark_types() {
    let mut client = client().await;
    let responses = execute(&mut client, sql("SELECT 7 / 2 AS d, 'x' AS s"))
        .await
        .unwrap();
    assert_eq!(
        pretty(&responses),
        [
            "+-----+---+",
            "| d   | s |",
            "+-----+---+",
            "| 3.5 | x |",
            "+-----+---+",
        ]
        .join("\n")
    );
    // Strings go to the client as Utf8, which PySpark reads, not as Utf8View.
    let batch = &batches(&responses)[0];
    assert_eq!(
        batch.schema().field(1).data_type(),
        &datafusion::arrow::datatypes::DataType::Utf8
    );
    let schema = responses.iter().find_map(|r| r.schema.clone()).unwrap();
    let Some(data_type::Kind::Struct(s)) = schema.kind else {
        panic!("schema is not a struct");
    };
    assert!(matches!(
        s.fields[0].data_type.as_ref().unwrap().kind,
        Some(data_type::Kind::Double(_))
    ));
    assert!(matches!(
        s.fields[1].data_type.as_ref().unwrap().kind,
        Some(data_type::Kind::String(_))
    ));
    // `TIMESTAMP` is in the session time zone, not `TIMESTAMP_NTZ`.
    let plan = rel(RelType::Project(Box::new(Project {
        input: Some(Box::new(sql("SELECT TIMESTAMP'2024-01-02 03:04:05' AS t"))),
        expressions: vec![col("t")],
    })));
    let responses = execute(&mut client, plan).await.unwrap();
    let schema = responses.iter().find_map(|r| r.schema.clone()).unwrap();
    let Some(data_type::Kind::Struct(s)) = schema.kind else {
        panic!("schema is not a struct");
    };
    assert!(matches!(
        s.fields[0].data_type.as_ref().unwrap().kind,
        Some(data_type::Kind::Timestamp(_))
    ));
}

#[tokio::test]
async fn runs_dataframe_plans_with_spark_names() {
    let mut client = client().await;
    // spark.range(6).filter(col("ID") % 2 == 0).select(col("id") * 10)
    let range = rel(RelType::Range(Range {
        start: None,
        end: 6,
        step: 1,
        num_partitions: None,
    }));
    let filter = rel(RelType::Filter(Box::new(Filter {
        input: Some(Box::new(range)),
        condition: Some(call(
            "==",
            vec![call("%", vec![col("ID"), long(2)]), long(0)],
        )),
    })));
    let project = rel(RelType::Project(Box::new(Project {
        input: Some(Box::new(filter)),
        expressions: vec![call("*", vec![col("id"), long(10)])],
    })));
    assert_eq!(
        pretty(&execute(&mut client, project).await.unwrap()),
        [
            "+-----------+",
            "| (id * 10) |",
            "+-----------+",
            "| 0         |",
            "| 20        |",
            "| 40        |",
            "+-----------+",
        ]
        .join("\n")
    );
}

#[tokio::test]
async fn formats_show_like_spark() {
    let mut client = client().await;
    let show = rel(RelType::ShowString(Box::new(ShowString {
        input: Some(Box::new(sql(
            "SELECT * FROM (VALUES (1, 'a'), (2, NULL), (3, 'c')) t(id, v)",
        ))),
        num_rows: 2,
        truncate: 20,
        vertical: false,
    })));
    let batch = &batches(&execute(&mut client, show).await.unwrap())[0];
    let text = datafusion::arrow::array::as_string_array(batch.column(0)).value(0);
    assert_eq!(
        text,
        [
            "+---+----+",
            "| id|   v|",
            "+---+----+",
            "|  1|   a|",
            "|  2|NULL|",
            "+---+----+",
            "only showing top 2 rows",
            "",
        ]
        .join("\n")
    );

    let show = rel(RelType::ShowString(Box::new(ShowString {
        input: Some(Box::new(sql(
            "SELECT TIMESTAMP'2024-01-02 03:04:05' AS a, TIMESTAMP_NTZ'2024-01-02 03:04:05.1' AS b",
        ))),
        num_rows: 20,
        truncate: 0,
        vertical: false,
    })));
    let batch = &batches(&execute(&mut client, show).await.unwrap())[0];
    let text = datafusion::arrow::array::as_string_array(batch.column(0)).value(0);
    assert!(
        text.contains("|2024-01-02 03:04:05|2024-01-02 03:04:05.1|"),
        "{text}"
    );
}

#[tokio::test]
async fn reports_analysis_errors_as_spark_exceptions() {
    let mut client = client().await;
    let project = rel(RelType::Project(Box::new(Project {
        input: Some(Box::new(sql("SELECT 1 AS a"))),
        expressions: vec![col("nope")],
    })));
    let status = execute(&mut client, project).await.unwrap_err();
    assert!(status.message().contains("UNRESOLVED_COLUMN"), "{status:?}");
    // PySpark raises the exception class named in the details' ErrorInfo.
    let details = String::from_utf8_lossy(status.details()).to_string();
    assert!(
        details.contains("org.apache.spark.sql.AnalysisException"),
        "{details}"
    );
}

#[tokio::test]
async fn reports_syntax_errors_as_parse_exceptions() {
    let mut client = client().await;
    let status = execute(&mut client, sql("SELECT [1, 2]"))
        .await
        .unwrap_err();
    let details = String::from_utf8_lossy(status.details()).to_string();
    assert!(
        details.contains("org.apache.spark.sql.catalyst.parser.ParseException"),
        "{details}"
    );
}

#[tokio::test]
async fn binds_sql_parameters() {
    let mut client = client().await;
    let positional = rel(RelType::Sql(Sql {
        query: "SELECT ? + 1 AS a, ? AS b".into(),
        pos_arguments: vec![
            long(41),
            expr(ExprType::Literal(pe::Literal {
                literal_type: Some(LiteralType::String("x".into())),
                ..Default::default()
            })),
        ],
        ..Default::default()
    }));
    let named = rel(RelType::Sql(Sql {
        query: "SELECT :n + 1 AS a".into(),
        named_arguments: HashMap::from([("n".to_string(), long(41))]),
        ..Default::default()
    }));
    for (plan, expected) in [(positional, "| 42 | x |"), (named, "| 42 |")] {
        let text = pretty(&execute(&mut client, plan).await.unwrap());
        assert!(text.contains(expected), "{text}");
    }
}

#[tokio::test]
async fn answers_the_settings_clients_read() {
    let mut client = client().await;
    let request = ConfigRequest {
        session_id: SESSION.into(),
        operation: Some(config_request::Operation {
            op_type: Some(config_request::operation::OpType::Get(
                config_request::Get {
                    keys: vec![
                        "spark.sql.session.timeZone".into(),
                        "spark.sql.ansi.enabled".into(),
                    ],
                },
            )),
        }),
        ..Default::default()
    };
    let pairs: HashMap<String, Option<String>> = client
        .config(request)
        .await
        .unwrap()
        .into_inner()
        .pairs
        .into_iter()
        .map(|kv| (kv.key, kv.value))
        .collect();
    assert_eq!(pairs["spark.sql.session.timeZone"].as_deref(), Some("UTC"));
    assert_eq!(pairs["spark.sql.ansi.enabled"].as_deref(), Some("true"));
}

async fn config(
    client: &mut SparkConnectServiceClient<Channel>,
    op_type: config_request::operation::OpType,
) -> Vec<(String, Option<String>)> {
    let request = ConfigRequest {
        session_id: SESSION.into(),
        operation: Some(config_request::Operation {
            op_type: Some(op_type),
        }),
        ..Default::default()
    };
    let response = client.config(request).await.unwrap().into_inner();
    response
        .pairs
        .into_iter()
        .map(|kv| (kv.key, kv.value))
        .collect()
}

#[tokio::test]
async fn sql_set_changes_the_settings_clients_read() {
    use config_request::operation::OpType;
    let mut client = client().await;
    let ansi = || {
        OpType::Get(config_request::Get {
            keys: vec!["spark.sql.ansi.enabled".into()],
        })
    };
    let set = |sql: &str| {
        command::CommandType::SqlCommand(SqlCommand {
            input: Some(self::sql(sql)),
            ..Default::default()
        })
    };
    command(&mut client, set("SET spark.sql.ansi.enabled = false"))
        .await
        .unwrap();
    let expected = vec![("spark.sql.ansi.enabled".to_string(), Some("false".into()))];
    assert_eq!(config(&mut client, ansi()).await, expected);
    let unset = OpType::Unset(config_request::Unset {
        keys: vec!["spark.sql.ansi.enabled".into()],
    });
    config(&mut client, unset).await;
    let expected = vec![("spark.sql.ansi.enabled".to_string(), Some("true".into()))];
    assert_eq!(config(&mut client, ansi()).await, expected);
}

#[tokio::test]
async fn names_and_types_local_rows_by_their_schema() {
    use datafusion::arrow::array::{Int64Array, StringArray};
    use datafusion::arrow::datatypes::{DataType, Field, Schema};
    use datafusion::arrow::ipc::writer::StreamWriter;
    use std::sync::Arc;

    let mut client = client().await;
    // createDataFrame([(1, "a"), (2, None)], "key INT, value STRING")
    let schema = Arc::new(Schema::new(vec![
        Field::new("_1", DataType::Int64, true),
        Field::new("_2", DataType::Utf8, true),
    ]));
    let batch = RecordBatch::try_new(
        Arc::clone(&schema),
        vec![
            Arc::new(Int64Array::from(vec![1, 2])),
            Arc::new(StringArray::from(vec![Some("a"), None])),
        ],
    )
    .unwrap();
    let mut writer = StreamWriter::try_new(Vec::new(), &schema).unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    let local = rel(RelType::LocalRelation(LocalRelation {
        data: Some(writer.into_inner().unwrap()),
        schema: Some("key INT, value STRING".into()),
    }));
    let responses = execute(&mut client, local).await.unwrap();
    assert_eq!(
        pretty(&responses),
        [
            "+-----+-------+",
            "| key | value |",
            "+-----+-------+",
            "| 1   | a     |",
            "| 2   |       |",
            "+-----+-------+",
        ]
        .join("\n")
    );
    assert_eq!(
        batches(&responses)[0].schema().field(0).data_type(),
        &DataType::Int32
    );
}

#[tokio::test]
async fn parses_ddl_schemas() {
    let mut client = client().await;
    let request = AnalyzePlanRequest {
        session_id: SESSION.into(),
        analyze: Some(analyze_plan_request::Analyze::DdlParse(
            analyze_plan_request::DdlParse {
                ddl_string: "a INT, b ARRAY<STRING> NOT NULL".into(),
            },
        )),
        ..Default::default()
    };
    let response = client.analyze_plan(request).await.unwrap().into_inner();
    let Some(analyze_plan_response::Result::DdlParse(parsed)) = response.result else {
        panic!("no DDL result");
    };
    let Some(data_type::Kind::Struct(s)) = parsed.parsed.unwrap().kind else {
        panic!("not a struct");
    };
    let fields: Vec<(String, bool)> = s
        .fields
        .iter()
        .map(|f| (f.name.clone(), f.nullable))
        .collect();
    assert_eq!(fields, vec![("a".into(), true), ("b".into(), false)]);
}

fn project(input: Relation, expressions: Vec<Expression>) -> Relation {
    rel(RelType::Project(Box::new(Project {
        input: Some(Box::new(input)),
        expressions,
    })))
}

fn int(v: i32) -> Expression {
    expr(ExprType::Literal(pe::Literal {
        literal_type: Some(LiteralType::Integer(v)),
        ..Default::default()
    }))
}

fn ascending(e: Expression) -> pe::SortOrder {
    pe::SortOrder {
        child: Some(Box::new(e)),
        direction: pe::sort_order::SortDirection::Ascending as i32,
        null_ordering: pe::sort_order::NullOrdering::SortNullsFirst as i32,
    }
}

async fn command(
    client: &mut SparkConnectServiceClient<Channel>,
    command_type: command::CommandType,
) -> Result<(), tonic::Status> {
    let request = ExecutePlanRequest {
        session_id: SESSION.into(),
        plan: Some(Plan {
            op_type: Some(plan::OpType::Command(Command {
                command_type: Some(command_type),
            })),
        }),
        ..Default::default()
    };
    let mut stream = client.execute_plan(request).await?.into_inner();
    while stream.message().await?.is_some() {}
    Ok(())
}

#[tokio::test]
async fn takes_sessions_from_the_factory() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server = SparkConnectServer::with_session_factory(|user| async move {
        let state = datafusion_spark_connect::spark_session_state(
            datafusion_spark_connect::spark_session_config(),
        );
        let ctx = datafusion::prelude::SessionContext::new_with_state(state);
        ctx.register_batch(
            "who",
            RecordBatch::try_from_iter([(
                "user",
                std::sync::Arc::new(datafusion::arrow::array::StringArray::from(vec![
                    user,
                ])) as datafusion::arrow::array::ArrayRef,
            )])?,
        )?;
        Ok(ctx)
    });
    tokio::spawn(
        tonic::transport::Server::builder()
            .add_service(server.into_service())
            .serve_with_incoming(TcpListenerStream::new(listener)),
    );
    let mut client = SparkConnectServiceClient::connect(format!("http://{addr}"))
        .await
        .unwrap();
    let request = ExecutePlanRequest {
        session_id: SESSION.into(),
        user_context: Some(UserContext {
            user_id: "alice".into(),
            ..Default::default()
        }),
        plan: Some(Plan {
            op_type: Some(plan::OpType::Root(sql("SELECT user FROM who"))),
        }),
        ..Default::default()
    };
    let mut stream = client.execute_plan(request).await.unwrap().into_inner();
    let mut responses = vec![];
    while let Some(r) = stream.message().await.unwrap() {
        responses.push(r);
    }
    assert!(
        pretty(&responses).contains("| alice |"),
        "{}",
        pretty(&responses)
    );
}

#[tokio::test]
async fn joins_aggregates_and_sorts() {
    let mut client = client().await;
    let left = sql("SELECT * FROM VALUES (1, 'a'), (1, 'b'), (2, 'c') t(k, v)");
    let right = sql("SELECT * FROM VALUES (1, 10), (2, 20) u(k, w)");
    let joined = rel(RelType::Join(Box::new(Join {
        left: Some(Box::new(left)),
        right: Some(Box::new(right)),
        join_type: join::JoinType::Inner as i32,
        using_columns: vec!["k".into()],
        ..Default::default()
    })));
    let aggregated = rel(RelType::Aggregate(Box::new(Aggregate {
        input: Some(Box::new(joined)),
        group_type: aggregate::GroupType::Groupby as i32,
        grouping_expressions: vec![col("k")],
        aggregate_expressions: vec![
            call("count", vec![int(1)]),
            call("sum", vec![col("w")]),
        ],
        ..Default::default()
    })));
    let sorted = rel(RelType::Sort(Box::new(Sort {
        input: Some(Box::new(project(
            aggregated,
            vec![expr(
                ExprType::UnresolvedStar(pe::UnresolvedStar::default()),
            )],
        ))),
        order: vec![ascending(col("k"))],
        is_global: Some(true),
    })));
    let text = pretty(&execute(&mut client, sorted).await.unwrap());
    assert!(text.contains("| k | count(1) | sum(w) |"), "{text}");
    assert!(text.contains("| 1 | 2        | 20     |"), "{text}");
    assert!(text.contains("| 2 | 1        | 20     |"), "{text}");
}
